import tempfile
import unittest
from pathlib import Path

from pyspark.ml.linalg import VectorUDT, Vectors
from pyspark.sql import types as T

from evaluation.pair_rescue import rescue_singletons
from so_dedup.metrics import Label, calibrate, load_labels
from evaluation.experiments.pairs.probe import select_rescue_threshold, select_threshold
from so_dedup.pipeline.spark import (
    candidate_pairs, cluster_questions, questions, score_pairs, score_values, spark_session,
)
from so_dedup.text import body_text, technical_tokens, tokens


class AlgorithmTest(unittest.TestCase):
    def test_pair_rescue_preserves_old_groups_and_prevents_chaining(self):
        membership = {1: 1, 2: 1, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7}
        rescues = [(1, 3, 0.9, 0.38), (3, 4, 0.8, 0.38), (2, 5, 0.99, 0.38), (6, 7, 0.5, 0.36)]
        self.assertEqual(rescue_singletons(membership, rescues), {1: 1, 2: 1, 3: 1, 4: 4, 5: 5, 6: 6, 7: 6})

    def test_pair_probe_calibrates_low_scores_and_keeps_rescue_in_band(self):
        labels = [
            Label(1, 2, True, "dev", "", ""), Label(3, 4, True, "dev", "", ""),
            Label(5, 6, False, "dev", "", ""), Label(7, 8, False, "dev", "", ""),
        ]
        lexical = {(1, 2): 0.42, (3, 4): 0.35, (5, 6): 0.35, (7, 8): 0.21}
        model = {(1, 2): 0.008, (3, 4): 0.002, (5, 6): 0.001, (7, 8): 0.0001}
        self.assertEqual(select_threshold(labels, model)[0]["threshold"], 0.002)
        model[(7, 8)] = 0.9
        rescue = select_rescue_threshold(labels, lexical, model, 0.39, 0.30)
        self.assertEqual((rescue["threshold"], rescue["tp"], rescue["fp"]), (0.002, 2, 0))

    def test_technical_tokens_preserve_sql_syntax(self):
        html = '<p>Keep only rows without NULL</p><pre>WHERE x &lt;&gt; 0 OR y IS NOT NULL ORDER BY NOW()</pre>'
        observed = technical_tokens(body_text(html))
        self.assertTrue({
            "only", "without", "where", "or", "<>", "not", "sql_phrase_is_not_null",
            "sql_phrase_order_by", "sql_func_now",
        }.issubset(observed))
        self.assertNotIn("sql_func_now", technical_tokens("send it now"))

    def test_text_and_weighted_scores(self):
        markup = '<blockquote><p>Possible duplicate of <a href="/q/9">target</a></p></blockquote>'
        markup += '<p>Preserve C++, C#, ERR-42 and <code>v8.0.34</code></p>'
        self.assertEqual(tokens(body_text(markup)), ["preserve", "c++", "c#", "err-42", "and", "v8.0.34"])
        self.assertAlmostEqual(score_values(0.8, 0.6, 1.0), 0.75)
        self.assertAlmostEqual(score_values(0.8, None, None), 0.8)
        self.assertIsNone(score_values(None, None, 1.0))

    def test_calibration_and_label_leakage(self):
        labels = [Label(1, 2, True, "dev", "", ""), Label(3, 4, False, "dev", "", ""),
                  Label(5, 6, True, "test", "", "")]
        selected, attempts = calibrate(labels, {(1, 2): 0.81, (3, 4): 0.7, (5, 6): 0.01})
        self.assertEqual(selected, 0.8)
        self.assertEqual(len(attempts), 8)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "labels.csv"
            path.write_text("left_id,right_id,duplicate,split\n1,2,1,dev\n1,3,0,test\n")
            with self.assertRaisesRegex(ValueError, "overlaps"):
                load_labels(path)


class SparkTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spark = spark_session("local[2]")

    @classmethod
    def tearDownClass(cls):
        cls.spark.stop()

    def test_scoring_profiles_use_specific_tags_and_symmetric_cross_match(self):
        a = Vectors.sparse(2, {0: 1.0})
        b = Vectors.sparse(2, {1: 1.0})
        features = self.spark.createDataFrame(
            [(1, a, b, ["mysql", "select"]), (2, b, a, ["mysql", "php"])],
            ["question_id", "title_vector", "body_vector", "tags"],
        )
        pairs = self.spark.createDataFrame([(1, 2), (2, 1)], "left_id long, right_id long")
        baseline, *_ = score_pairs(pairs, features).collect()
        specific, *_ = score_pairs(pairs, features, "specific-tags").collect()
        cross = score_pairs(pairs, features, "cross-field").collect()
        self.assertAlmostEqual(baseline.tags_score, 1 / 3)
        self.assertEqual(specific.tags_score, 0.0)
        self.assertEqual([row.cross_score for row in cross], [1.0, 1.0])
        self.assertEqual([row.score for row in cross], [0.25, 0.25])

    def test_three_question_bridge(self):
        schema = T.StructType([
            T.StructField("question_id", T.LongType()),
            T.StructField("title_vector", VectorUDT()),
            T.StructField("body_vector", VectorUDT()),
            T.StructField("tags", T.ArrayType(T.StringType())),
            T.StructField("score", T.LongType()),
            T.StructField("accepted_answer_id", T.LongType()),
        ])
        a = Vectors.sparse(2, {0: 1.0})
        b = Vectors.sparse(2, {0: 0.8, 1: 0.6})
        c = Vectors.sparse(2, {1: 1.0})
        features = self.spark.createDataFrame([
            (1, a, a, ["python", "list"], 5, 10), (2, b, b, ["python", "list"], 20, None),
            (3, c, c, ["python", "list"], 1, None),
        ], schema)
        edges = self.spark.createDataFrame([(1, 2, 0.82), (2, 3, 0.80)], "left_id long, right_id long, score double")
        with tempfile.TemporaryDirectory() as directory:
            result = cluster_questions(features, edges, 0.75, directory).collect()
        self.assertEqual({row.question_id: row.representative_id for row in result}, {1: 1, 2: 1, 3: 3})

    def test_duplicate_id_empty_fields_and_fewer_than_ten_candidates(self):
        rows = [
            (1, "Find NULL values", "", None, 2, 111, None),
            (1, "This row loses", "<p>body</p>", ["mysql"], 4, None, None),
            (2, "Find NULL values", None, ["mysql", " MYSQL "], 2, None, ""),
            (3, "", "<p>WHERE x NOT IN (3) OR y &gt; NOW()</p>", [], 1, None, ""),
        ]
        schema = "question_id long, title string, body_html string, tags array<string>, score long, accepted_answer_id long, link string"
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "source")
            self.spark.createDataFrame(rows, schema).write.parquet(path)
            cleaned = questions(self.spark, path, 10)
            observed = {row.question_id: row for row in cleaned.collect()}
            self.assertEqual(len(observed), 3)
            self.assertEqual(observed[1].tags, [])
            self.assertEqual(observed[2].tags, ["mysql"])
            self.assertEqual(observed[1].title, "Find NULL values")
            self.assertTrue({"where", "not", "or", ">", "sql_phrase_not_in", "sql_func_now"}.issubset(
                observed[3].body_tokens
            ))
            candidates, _ = candidate_pairs(cleaned)
            self.assertEqual({(row.question_id, row.neighbor_id) for row in candidates.collect()}, {(1, 2), (2, 1)})


if __name__ == "__main__":
    unittest.main()
