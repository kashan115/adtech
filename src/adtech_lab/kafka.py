from __future__ import annotations

import os
import time

from confluent_kafka import Consumer, KafkaException, Producer

from adtech_lab.feedback import Event, FeedbackStore


def connection_config() -> dict:
    config = {"bootstrap.servers": os.environ.get("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")}
    for variable, key in [
        ("KAFKA_SECURITY_PROTOCOL", "security.protocol"),
        ("KAFKA_SASL_MECHANISM", "sasl.mechanism"),
        ("KAFKA_SASL_USERNAME", "sasl.username"),
        ("KAFKA_SASL_PASSWORD", "sasl.password"),
        ("KAFKA_SSL_CA_LOCATION", "ssl.ca.location"),
    ]:
        if variable in os.environ:
            config[key] = os.environ[variable]
    return config


def publish(events: list[Event], topic: str) -> dict:
    producer = Producer({**connection_config(), "enable.idempotence": True})
    errors = []

    def delivered(error, message) -> None:
        if error is not None:
            errors.append(str(error))

    for event in events:
        producer.produce(
            topic, key=event.user_id.encode(), value=event.payload().encode(), on_delivery=delivered
        )
        producer.poll(0)
    remaining = producer.flush(30)
    if remaining or errors:
        raise RuntimeError(f"Kafka delivery failed: outstanding={remaining}, errors={errors}")
    return {"transport": "kafka", "published": len(events), "topic": topic}


def consume(database: str, topic: str, group: str, max_events: int, idle_seconds: float) -> dict:
    if max_events < 1 or idle_seconds <= 0:
        raise ValueError("max_events and idle_seconds must be positive")
    consumer = Consumer(
        {
            **connection_config(),
            "group.id": group,
            "enable.auto.commit": False,
            "enable.auto.offset.store": False,
            "auto.offset.reset": "earliest",
        }
    )
    count = applied = 0
    try:
        consumer.subscribe([topic])
        idle_since = time.monotonic()
        with FeedbackStore(database) as store:
            while count < max_events and time.monotonic() - idle_since < idle_seconds:
                message = consumer.poll(0.5)
                if message is None:
                    continue
                if message.error():
                    raise KafkaException(message.error())
                payload = message.value()
                if payload is None:
                    raise ValueError("Unexpected Kafka tombstone; offset was not committed")
                event = Event.from_payload(payload)
                applied += store.apply(event)
                # A crash after the database commit replays safely through event deduplication.
                consumer.commit(message=message, asynchronous=False)
                count += 1
                idle_since = time.monotonic()
    finally:
        consumer.close()
    return {"transport": "kafka", "read": count, "applied": applied, "topic": topic}
