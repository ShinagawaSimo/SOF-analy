"""Distributed feature extraction, bounded candidate retrieval and clustering."""

import os
import sys
import time
from pathlib import Path

from pyspark.ml.feature import HashingTF, IDF, MinHashLSH, Normalizer, StopWordsRemover
from pyspark.sql import SparkSession, Window, functions as F, types as T

from ..metrics import calibrate, write_json
from ..similarity.profiles import DEFAULT_SCORER, PROFILES, blend_scores as score_values
from ..text import TECHNICAL_STOPWORD_EXCEPTIONS, body_text, technical_tokens

SEED = 42
MAX_BUCKET = 200
MAX_CANDIDATES = 100
VECTOR_SIZE = 1 << 18
CHANNELS = ("title", "body")
GRAPH_COORDINATE = "io.graphframes:graphframes-spark3_2.12:0.12.3"


def spark_session(master, *, shuffle_partitions=None):
    spark = SparkSession.builder.appName("stackoverflow-dedup").master(master)
    default_partitions = 16 if master.startswith("local") else 200
    spark.config("spark.sql.shuffle.partitions", shuffle_partitions or default_partitions)
    spark.config("spark.ui.showConsoleProgress", "false")
    spark.config("spark.sql.maxPlanStringLength", "16000")
    if master.startswith("local"):
        os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
        spark.config("spark.driver.bindAddress", "127.0.0.1")
        spark.config("spark.driver.host", "127.0.0.1")
    jars = sorted(Path(".ivy/jars").glob("graphframes-*.jar"))
    if jars:
        spark.config("spark.jars", ",".join(str(jar.resolve()) for jar in jars))
    else:
        spark.config("spark.jars.ivy", str(Path(".ivy").resolve()))
        spark.config("spark.jars.packages", GRAPH_COORDINATE)
    session = spark.getOrCreate()
    session.sparkContext.setLogLevel("WARN")
    return session


def questions(spark, source, sample_size, required_ids=(), *, fixed_ids=None):
    fields = ("question_id", "title", "body_html", "tags", "score", "accepted_answer_id", "link")
    raw = spark.read.parquet(source).select(*fields).where(F.col("question_id") > 0)
    if len(required_ids) > sample_size:
        raise ValueError("Sample size is smaller than the number of required question IDs.")
    ordering = Window.partitionBy("question_id").orderBy(
        F.col("accepted_answer_id").isNotNull().desc(), F.col("score").desc_nulls_last(),
        F.col("title").asc_nulls_last(), F.col("body_html").asc_nulls_last(),
        F.col("accepted_answer_id").asc_nulls_last(),
        F.to_json("tags").asc_nulls_last(), F.col("link").asc_nulls_last(),
    )
    priority = F.col("question_id").isin(sorted(required_ids)) if required_ids else F.lit(False)
    if fixed_ids is None:
        sampled_ids = raw.select("question_id").distinct().orderBy(
            priority.desc(), F.xxhash64("question_id", F.lit(SEED)), "question_id"
        ).limit(sample_size)
    else:
        sampled_ids = F.broadcast(spark.createDataFrame([(identifier,) for identifier in fixed_ids], "question_id long"))
    sampled = raw.join(sampled_ids, "question_id").withColumn(
        "selection", F.row_number().over(ordering)
    ).where("selection = 1").drop("selection")
    clean_body = F.udf(body_text, T.StringType())
    tokenize = F.udf(technical_tokens, T.ArrayType(T.StringType(), False))
    stop_words = sorted(
        set(StopWordsRemover.loadDefaultStopWords("english")) - TECHNICAL_STOPWORD_EXCEPTIONS
    )
    empty = F.array().cast("array<string>")
    cleaned = sampled.withColumn("title", F.coalesce(F.trim("title"), F.lit("")))
    cleaned = cleaned.withColumn("body", clean_body("body_html")).drop("body_html")
    cleaned = cleaned.withColumn("tags", F.array_sort(F.array_distinct(F.filter(
        F.transform(F.coalesce("tags", empty), lambda tag: F.lower(F.trim(tag))),
        lambda tag: tag.isNotNull() & (tag != ""),
    ))))
    for channel in CHANNELS:
        cleaned = cleaned.withColumn(f"{channel}_raw_tokens", tokenize(channel))
        cleaned = StopWordsRemover(
            inputCol=f"{channel}_raw_tokens", outputCol=f"{channel}_tokens", stopWords=stop_words
        ).transform(cleaned).drop(f"{channel}_raw_tokens")
    return cleaned


def vectorize(frame):
    for channel in CHANNELS:
        frequency = f"{channel}_tf"
        weighted = f"{channel}_tfidf"
        frame = HashingTF(
            numFeatures=VECTOR_SIZE, inputCol=f"{channel}_tokens", outputCol=frequency
        ).transform(frame)
        frame = IDF(inputCol=frequency, outputCol=weighted).fit(frame).transform(frame)
        frame = Normalizer(inputCol=weighted, outputCol=f"{channel}_vector").transform(frame)
        frame = frame.drop(weighted, frequency)
    return frame


def channel_buckets(questions, channel):
    token_column = f"{channel}_tokens"
    nonempty = questions.select("question_id", token_column).where(F.size(token_column) > 0)
    if not nonempty.take(1):
        return questions.sparkSession.createDataFrame([], "question_id long, hash_table int, signature long")
    binary = HashingTF(
        numFeatures=VECTOR_SIZE, binary=True, inputCol=token_column, outputCol="binary"
    ).transform(nonempty)
    hashes = MinHashLSH(
        inputCol="binary", outputCol="hashes", numHashTables=8, seed=SEED
    ).fit(binary).transform(binary)
    signature_values = F.udf(lambda values: [int(vector[0]) for vector in values], T.ArrayType(T.LongType()))
    return hashes.select("question_id", F.posexplode(signature_values("hashes")).alias("hash_table", "signature"))


def jaccard(left, right):
    common, union = F.size(F.array_intersect(left, right)), F.size(F.array_union(left, right))
    return F.when(union > 0, common / union).otherwise(F.lit(0.0))


def candidate_pairs(questions):
    pairs = []
    bucket_report = {}
    for channel in CHANNELS:
        keys = ["hash_table", "signature"]
        buckets = channel_buckets(questions, channel).persist()
        counts = buckets.groupBy(*keys).count()
        summary = counts.agg(
            F.count("*").alias("buckets"),
            F.count(F.when(F.col("count") > MAX_BUCKET, True)).alias("skipped"),
            F.max("count").alias("largest"),
        ).first().asDict()
        bucket_report[channel] = summary
        eligible = buckets.join(counts.where(F.col("count").between(2, MAX_BUCKET)).select(*keys), keys)
        channel_pairs = eligible.alias("a").join(eligible.alias("b"), keys).where(
            F.col("a.question_id") < F.col("b.question_id")
        ).select(F.col("a.question_id").alias("left_id"), F.col("b.question_id").alias("right_id"))
        pairs.append(channel_pairs)
    distinct = pairs[0].unionByName(pairs[1]).distinct()
    all_tokens = questions.select("question_id", "title_tokens", "body_tokens")
    rough = distinct.join(all_tokens.alias("a"), F.col("left_id") == F.col("a.question_id")).join(
        all_tokens.alias("b"), F.col("right_id") == F.col("b.question_id")
    ).select(
        "left_id", "right_id",
        F.greatest(jaccard("a.title_tokens", "b.title_tokens"), jaccard("a.body_tokens", "b.body_tokens")).alias("overlap"),
    )
    directed = rough.select(F.col("left_id").alias("question_id"), F.col("right_id").alias("neighbor_id"), "overlap")
    directed = directed.unionByName(rough.select(
        F.col("right_id").alias("question_id"), F.col("left_id").alias("neighbor_id"), "overlap"
    ))
    window = Window.partitionBy("question_id").orderBy(F.desc("overlap"), F.asc("neighbor_id"))
    return directed.withColumn("candidate_rank", F.row_number().over(window)).where(
        F.col("candidate_rank") <= MAX_CANDIDATES
    ).drop("overlap", "candidate_rank"), bucket_report


def sparse_cosine(left, right):
    if not left.numNonzeros() or not right.numNonzeros():
        return None
    return min(1.0, max(0.0, round(float(left.dot(right)), 12)))


def pair_signals(pairs, features):
    cosine = F.udf(sparse_cosine, T.DoubleType())
    vectors = features.select("question_id", "title_vector", "body_vector", "tags")
    joined = pairs.join(vectors.alias("a"), F.col("left_id") == F.col("a.question_id")).join(
        vectors.alias("b"), F.col("right_id") == F.col("b.question_id")
    )
    def tags_score(left, right):
        return F.when((F.size(left) > 0) & (F.size(right) > 0), jaccard(left, right))

    return joined.select(
        "left_id", "right_id",
        cosine("a.title_vector", "b.title_vector").alias("title_score"),
        cosine("a.body_vector", "b.body_vector").alias("body_score"),
        tags_score(F.col("a.tags"), F.col("b.tags")).alias("raw_tags_score"),
        tags_score(
            F.array_remove("a.tags", "mysql"), F.array_remove("b.tags", "mysql"),
        ).alias("specific_tags_score"),
        F.greatest(
            cosine("a.title_vector", "b.body_vector"), cosine("b.title_vector", "a.body_vector"),
        ).alias("cross_score"),
    )


def combined_score(scorer):
    profile = PROFILES[scorer]
    weights = profile.weights
    combine = F.udf(lambda title, body, tags, cross: score_values(title, body, tags, cross, weights=weights), T.DoubleType())
    cross = F.col("cross_score") if len(weights) == 4 else F.lit(None).cast("double")
    return F.round(combine("title_score", "body_score", profile.tag_feature, cross), 12)


def score_pairs(pairs, features, scorer=DEFAULT_SCORER):
    profile = PROFILES[scorer]
    signals = pair_signals(pairs, features)
    columns = ["left_id", "right_id", "title_score", "body_score", F.col(profile.tag_feature).alias("tags_score")]
    if len(profile.weights) == 4:
        columns.append("cross_score")
    return signals.select(*columns, combined_score(scorer).alias("score"))


def cluster_questions(features, scores, threshold, checkpoint, scorer=DEFAULT_SCORER, *, adjust_review=None):
    spark = features.sparkSession
    ids = features.select("question_id")
    edges = scores.where(F.col("score") >= threshold) if threshold is not None else scores.limit(0)
    if not edges.take(1):
        membership = ids.withColumn("representative_id", F.col("question_id"))
    else:
        from graphframes import GraphFrame

        spark.sparkContext.setCheckpointDir(checkpoint)
        graph = GraphFrame(
            ids.select(F.col("question_id").alias("id")),
            edges.select(F.col("left_id").alias("src"), F.col("right_id").alias("dst")),
        )
        components = graph.connectedComponents(algorithm="two_phase").select(F.col("id").alias("question_id"), "component")
        priority = Window.partitionBy("component").orderBy(
            F.col("accepted_answer_id").isNotNull().desc(), F.desc_nulls_last("score"), F.asc("question_id")
        )
        reps = components.join(features.select("question_id", "accepted_answer_id", "score"), "question_id")
        reps = reps.withColumn("pick", F.row_number().over(priority)).where("pick = 1").select(
            "component", F.col("question_id").alias("representative_id")
        )
        assignments = components.join(reps, "component").select("question_id", "representative_id")
        review = assignments.where("question_id <> representative_id").select(
            F.col("question_id").alias("left_id"), F.col("representative_id").alias("right_id")
        )
        reviews = score_pairs(review, features, scorer)
        if adjust_review is not None:
            reviews = adjust_review(reviews)
        approved = reviews.where(F.col("score") >= threshold).select(
            F.col("left_id").alias("question_id"), F.col("right_id").alias("representative_id")
        )
        valid = approved.unionByName(assignments.where("question_id = representative_id"))
        membership = ids.join(valid, "question_id", "left").withColumn(
            "representative_id", F.coalesce("representative_id", "question_id")
        )
    return membership.withColumn("cluster_id", F.col("representative_id")).withColumn(
        "cluster_size", F.count("*").over(Window.partitionBy("representative_id"))
    )


def build(spark, args, labels):
    start = time.monotonic()
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    required_ids = set(args.include_id) | {question for label in labels for question in label.pair}
    fixed_ids = None
    if args.sample_ids:
        identifiers = [int(line) for line in Path(args.sample_ids).read_text(encoding="utf-8").splitlines() if line.strip()]
        fixed_ids = set(identifiers)
        if len(identifiers) != args.sample_size or len(fixed_ids) != len(identifiers) or min(fixed_ids) < 1:
            raise ValueError("--sample-ids must contain --sample-size distinct positive IDs.")
        if not required_ids <= fixed_ids:
            raise ValueError("--sample-ids must contain every label and included ID.")
    table_root = (args.shared_output or str(output)).rstrip("/")
    checkpoint = f"{table_root}/checkpoints"
    spark.sparkContext.setCheckpointDir(checkpoint)
    clean = questions(spark, args.questions, args.sample_size, required_ids, fixed_ids=fixed_ids).checkpoint(eager=True).persist()
    row_count = clean.count()
    if not row_count:
        raise ValueError("Question sample has no valid question IDs.")
    if fixed_ids is not None and row_count != len(fixed_ids):
        raise ValueError(f"Expected {len(fixed_ids)} manifest IDs, found {row_count} in the input.")
    if required_ids:
        found = {row.question_id for row in clean.where(F.col("question_id").isin(list(required_ids))).select("question_id").collect()}
        if missing := required_ids - found:
            raise ValueError(f"Label question IDs absent from source: {sorted(missing)[:10]}")
    features = vectorize(clean).checkpoint(eager=True).persist()
    coarse, buckets = candidate_pairs(clean)
    coarse = coarse.checkpoint(eager=True).persist()
    directed_count = coarse.count()
    pairs = coarse.select(
        F.least("question_id", "neighbor_id").alias("left_id"),
        F.greatest("question_id", "neighbor_id").alias("right_id"),
    ).distinct()
    scores = score_pairs(pairs, features, args.scorer).checkpoint(eager=True).persist()
    pair_count = scores.count()
    threshold, attempts = args.threshold, []
    if labels and threshold is None:
        dev_pairs = [label.pair for label in labels if label.split == "dev"]
        ids = spark.createDataFrame(dev_pairs, "left_id long, right_id long")
        label_scores = scores.join(F.broadcast(ids), ["left_id", "right_id"]).where(F.col("score").isNotNull())
        threshold, attempts = calibrate(labels, {(row.left_id, row.right_id): row.score for row in label_scores.collect()})
    directed_scores = coarse.withColumn("left_id", F.least("question_id", "neighbor_id")).withColumn(
        "right_id", F.greatest("question_id", "neighbor_id")
    ).join(scores, ["left_id", "right_id"]).drop("left_id", "right_id")
    title_order = Window.partitionBy("question_id").orderBy(F.desc("title_score"), F.asc("neighbor_id"))
    baseline = directed_scores.where(F.col("title_score").isNotNull()).withColumn("rank", F.row_number().over(title_order))
    total_order = Window.partitionBy("question_id").orderBy(F.desc("score"), F.asc("neighbor_id"))
    retrieval = directed_scores.where(F.col("score").isNotNull()).withColumn("rank", F.row_number().over(total_order))
    clustering = cluster_questions(features, scores, threshold, checkpoint, args.scorer)
    writer = {
        "questions": clean.select("question_id", "title", "body", "tags", "link"),
        "candidates": scores,
        "directed_candidates": directed_scores.select("question_id", "neighbor_id", "score"),
        "baseline": baseline.where("rank <= 10").select("question_id", "neighbor_id", "rank", F.col("title_score").alias("score")),
        "retrieval": retrieval.where("rank <= 10"),
        "clusters": clustering,
    }
    for name, table in writer.items():
        table.write.mode("overwrite").parquet(f"{table_root}/{name}")
    cluster_counts = spark.read.parquet(f"{table_root}/clusters").where("question_id = representative_id")
    summary = cluster_counts.agg(
        F.count("*").alias("total"), F.count(F.when(F.col("cluster_size") > 1, True)).alias("multi_member"),
        F.max("cluster_size").alias("largest"),
    ).first().asDict()
    result = {
        "status": "calibrated" if attempts and threshold is not None else "trial" if threshold is not None else "pending_validation",
        "questions": row_count, "seed": SEED, "master": spark.sparkContext.master,
        "application_id": spark.sparkContext.applicationId, "table_root": table_root,
        "candidate_pairs": pair_count, "directed_candidates": directed_count, "buckets": buckets,
        "clusters": summary, "threshold": threshold, "calibration": attempts,
        "scorer": args.scorer, "weights": PROFILES[args.scorer].weights, "seconds": round(time.monotonic() - start, 2),
    }
    write_json(output / "build.json", result)
    return result
