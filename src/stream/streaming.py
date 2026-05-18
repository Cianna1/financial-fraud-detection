# streaming.py
# Kafka + Spark Structured Streaming + XGBoost + Redis + durable_rules

import json
import os
import sys
import time
import traceback
from pathlib import Path

import joblib
import numpy as np
import redis
from durable.lang import post
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, from_json
from pyspark.sql.types import DoubleType, StructType

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import engine.rules as rules  # noqa: E402

FEATURE_COLUMNS = [f"V{i}" for i in range(1, 29)] + ["Amount"]

ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT / "models"

os.environ.setdefault("HADOOP_HOME", str(ROOT / "hadoop"))

spark = (
    SparkSession.builder.appName("FraudDetectionStreaming")
    .config("spark.jars.packages", "org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.0")
    .getOrCreate()
)

kafka_bootstrap = "localhost:9092"
topic = "transactions"

schema = StructType()
for name in FEATURE_COLUMNS:
    schema = schema.add(name, DoubleType())

model, threshold = joblib.load(MODELS_DIR / "fraud_detector.pkl")
redis_client = redis.StrictRedis(host="localhost", port=6379, db=0)


def wait_for_rule_result(msg_id: str, timeout_s: float = 0.5):
    rules.rule_results.pop(msg_id, None)
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if msg_id in rules.rule_results:
            return rules.rule_results.pop(msg_id)
        time.sleep(0.001)
    return rules.rule_results.pop(msg_id, None)


def process_batch(df, _):
    print("⚡收到一批数据")
    df.show(truncate=False)
    records = df.collect()

    for row in records:
        data = row.asDict()
        msg_id = str(hash(json.dumps(data, sort_keys=True)))
        vector = np.array([[float(data[col]) for col in FEATURE_COLUMNS]])
        score = float(model.predict_proba(vector)[:, 1][0])

        clean_data = {col: float(data[col]) for col in FEATURE_COLUMNS}
        clean_data["__id__"] = msg_id

        try:
            post("fraud", clean_data)
            rule_result = wait_for_rule_result(msg_id)
        except Exception as e:
            print(f"⚠️ 规则引擎抛出异常: {repr(e)}")
            traceback.print_exc()
            rule_result = None

        hit = rule_result is not None
        if hit:
            print(f"🎯 命中规则: {rule_result}")

        final_flag = int(score >= threshold or hit)

        redis_client.set(
            f"tx:{msg_id}",
            json.dumps(
                {
                    "score": round(score, 4),
                    "rule_hit": hit,
                    "rule": rule_result["rule"] if hit else None,
                    "risk": rule_result["risk"] if hit else None,
                    "final_flag": final_flag,
                }
            ),
        )
        print(
            f"✅ 写入 Redis → key: tx:{msg_id}, "
            f"score={score:.4f}, rule_hit={hit}, final_flag={final_flag}"
        )


kafka_df = (
    spark.readStream.format("kafka")
    .option("kafka.bootstrap.servers", kafka_bootstrap)
    .option("subscribe", topic)
    .load()
)

json_df = (
    kafka_df.selectExpr("CAST(value AS STRING)")
    .select(from_json(col("value"), schema).alias("data"))
    .select("data.*")
)

query = json_df.writeStream.outputMode("append").foreachBatch(process_batch).start()

print("🔥 Spark 流式任务已启动...")
query.awaitTermination()
