from kafka import KafkaProducer
import json
import time
import pandas as pd

FEATURE_COLUMNS = [f"V{i}" for i in range(1, 29)] + ["Amount"]

producer = KafkaProducer(
    bootstrap_servers="localhost:9092",
    value_serializer=lambda v: json.dumps(v).encode("utf-8"),
)

topic = "transactions"

df = pd.read_csv("data/creditcard.csv").head(20)
df.to_parquet("historical_transactions.parquet", index=False)

for idx, row in df.iterrows():
    record = {col: float(row[col]) for col in FEATURE_COLUMNS}
    producer.send(topic, record)
    print(f"📤 已发送第 {idx + 1} 条: {record}")
    time.sleep(0.5)

producer.flush()
print("✅ 所有历史记录已完成发送")

time.sleep(2)

import redis

r = redis.StrictRedis(host="localhost", port=6379, db=0)
print("\n🧾 Redis 中已处理结果预览（最多显示 10 条）:")
count = 0
for key in r.scan_iter("tx:*"):
    value = r.get(key)
    print(f"🔍 {key.decode()}: {json.loads(value)}")
    count += 1
    if count >= 10:
        break
