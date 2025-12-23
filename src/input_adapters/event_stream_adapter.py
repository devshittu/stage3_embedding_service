"""
Event Stream Input Adapter.

Consumes ProcessedDocument events from Stage 2 via event streams:
- Redis Streams
- Kafka
- Webhooks

Implements CloudEvents v1.0 specification for interoperability.
"""

import json
import logging
from typing import Iterator, Dict, Any, Optional, Callable
import time

from src.schemas.data_models import ProcessedDocument

logger = logging.getLogger(__name__)


# Redis Streams Adapter
try:
    import redis

    REDIS_AVAILABLE = True
except ImportError:
    REDIS_AVAILABLE = False
    logger.warning("Redis not available. Install with: pip install redis")


class RedisStreamsAdapter:
    """
    Adapter for consuming ProcessedDocument events from Redis Streams.

    Compatible with Stage 2's Redis Streams event publishing.
    """

    def __init__(
        self,
        redis_url: str = "redis://localhost:6379/1",
        stream_name: str = "nlp-events",
        consumer_group: str = "stage3-embeddings",
        consumer_name: str = "consumer-1",
    ):
        """
        Initialize Redis Streams adapter.

        Args:
            redis_url: Redis connection URL
            stream_name: Name of the Redis stream
            consumer_group: Consumer group name
            consumer_name: Consumer name within the group
        """
        if not REDIS_AVAILABLE:
            raise ImportError(
                "Redis is required. Install with: pip install redis"
            )

        self.redis_url = redis_url
        self.stream_name = stream_name
        self.consumer_group = consumer_group
        self.consumer_name = consumer_name

        # Connect to Redis
        self.client = redis.Redis.from_url(redis_url)

        # Create consumer group if it doesn't exist
        try:
            self.client.xgroup_create(
                self.stream_name, self.consumer_group, id="0", mkstream=True
            )
            logger.info(f"Created consumer group {self.consumer_group}")
        except redis.exceptions.ResponseError as e:
            if "BUSYGROUP" in str(e):
                logger.info(f"Consumer group {self.consumer_group} already exists")
            else:
                raise

        logger.info(
            f"Initialized RedisStreamsAdapter: stream={stream_name}, group={consumer_group}"
        )

    def consume(
        self, block_ms: int = 5000, count: int = 10, auto_ack: bool = True
    ) -> Iterator[ProcessedDocument]:
        """
        Consume events from Redis stream.

        Args:
            block_ms: Milliseconds to block waiting for messages (0 = non-blocking)
            count: Maximum number of messages to read per call
            auto_ack: Whether to automatically acknowledge messages

        Yields:
            ProcessedDocument objects from events
        """
        logger.info(f"Consuming from Redis stream {self.stream_name}")

        while True:
            try:
                # Read messages from stream
                messages = self.client.xreadgroup(
                    self.consumer_group,
                    self.consumer_name,
                    {self.stream_name: ">"},
                    count=count,
                    block=block_ms,
                )

                if not messages:
                    # No messages available, yield control
                    time.sleep(0.1)
                    continue

                for stream_name, stream_messages in messages:
                    for message_id, data in stream_messages:
                        try:
                            # Parse CloudEvent
                            event_json = data.get(b"event", b"{}")
                            event = json.loads(event_json)

                            # Extract ProcessedDocument from event data
                            event_type = (
                                "com.storytelling.nlp.document.processed"
                            )
                            if event.get("type") == event_type:
                                doc_id = event["data"]["document_id"]

                                # For now, we expect the document to be
                                # available via other means. In a full
                                # implementation, we might fetch it from
                                # the location
                                logger.debug(
                                    f"Received event for document {doc_id}"
                                )

                                # Acknowledge message
                                if auto_ack:
                                    self.client.xack(
                                        self.stream_name,
                                        self.consumer_group,
                                        message_id,
                                    )

                                # Note: This adapter expects documents to
                                # be retrieved separately. For direct
                                # document transmission, use webhook
                                # adapter instead
                                # Placeholder - actual implementation
                                # would fetch doc
                                yield None

                        except Exception as e:
                            msg_id_str = str(message_id)
                            logger.error(
                                f"Failed to process message {msg_id_str}: {e}"
                            )
                            if not auto_ack:
                                # Leave message unacknowledged for retry
                                continue

            except KeyboardInterrupt:
                logger.info("Stopping Redis consumer")
                break
            except Exception as e:
                logger.error(f"Error consuming from Redis: {e}")
                time.sleep(5)  # Wait before retry

    def acknowledge(self, message_id: str):
        """Manually acknowledge a message."""
        self.client.xack(self.stream_name, self.consumer_group, message_id)


# Kafka Adapter
try:
    from kafka import KafkaConsumer

    KAFKA_AVAILABLE = True
except ImportError:
    KAFKA_AVAILABLE = False
    logger.warning("Kafka not available. Install with: pip install kafka-python")


class KafkaAdapter:
    """
    Adapter for consuming ProcessedDocument events from Kafka.

    Compatible with Stage 2's Kafka event publishing.
    """

    def __init__(
        self,
        kafka_brokers: str = "localhost:9092",
        topic: str = "nlp-document-events",
        group_id: str = "stage3-embeddings",
    ):
        """
        Initialize Kafka adapter.

        Args:
            kafka_brokers: Comma-separated list of Kafka brokers
            topic: Kafka topic name
            group_id: Consumer group ID
        """
        if not KAFKA_AVAILABLE:
            raise ImportError("Kafka is required. Install with: pip install kafka-python")

        self.kafka_brokers = kafka_brokers.split(",")
        self.topic = topic
        self.group_id = group_id

        # Create Kafka consumer
        self.consumer = KafkaConsumer(
            topic,
            bootstrap_servers=self.kafka_brokers,
            group_id=group_id,
            auto_offset_reset="earliest",
            enable_auto_commit=True,
            value_deserializer=lambda m: json.loads(m.decode("utf-8")),
        )

        logger.info(f"Initialized KafkaAdapter: topic={topic}, group={group_id}")

    def consume(self) -> Iterator[ProcessedDocument]:
        """
        Consume events from Kafka topic.

        Yields:
            ProcessedDocument objects from events
        """
        logger.info(f"Consuming from Kafka topic {self.topic}")

        try:
            for message in self.consumer:
                try:
                    event = message.value

                    # Extract ProcessedDocument from CloudEvent
                    if event.get("type") == "com.storytelling.nlp.document.processed":
                        doc_id = event["data"]["document_id"]
                        logger.debug(f"Received Kafka event for document {doc_id}")

                        # Placeholder - similar to Redis adapter
                        yield None

                except Exception as e:
                    logger.error(f"Failed to process Kafka message: {e}")

        except KeyboardInterrupt:
            logger.info("Stopping Kafka consumer")
        except Exception as e:
            logger.error(f"Error consuming from Kafka: {e}")
        finally:
            self.consumer.close()


# Webhook Adapter (for receiving HTTP POST events)
class WebhookEventHandler:
    """
    Handler for processing webhook events containing ProcessedDocuments.

    To be used with FastAPI webhook endpoint.
    """

    def __init__(self, callback: Optional[Callable[[ProcessedDocument], None]] = None):
        """
        Initialize webhook event handler.

        Args:
            callback: Optional callback function to process documents
        """
        self.callback = callback
        logger.info("Initialized WebhookEventHandler")

    def handle_event(self, event: Dict[str, Any]) -> bool:
        """
        Handle incoming webhook event.

        Args:
            event: CloudEvent dictionary

        Returns:
            True if successfully processed, False otherwise
        """
        try:
            # Validate CloudEvent structure
            if event.get("specversion") != "1.0":
                logger.error("Invalid CloudEvent version")
                return False

            event_type = event.get("type")
            if event_type == "com.storytelling.nlp.document.processed":
                data = event.get("data", {})

                # If event contains full document, process it
                if "document" in data:
                    doc_data = data["document"]
                    doc = ProcessedDocument(**doc_data)

                    if self.callback:
                        self.callback(doc)

                    logger.info(f"Processed webhook event for document {doc.document_id}")
                    return True
                else:
                    # Event only contains reference, need to fetch document
                    doc_id = data.get("document_id")
                    logger.info(f"Received event reference for document {doc_id}")
                    return True

            else:
                logger.warning(f"Unsupported event type: {event_type}")
                return False

        except Exception as e:
            logger.error(f"Failed to handle webhook event: {e}")
            return False


# Unified Event Stream Consumer
class EventStreamConsumer:
    """
    Unified consumer for all event stream types.

    Automatically selects the appropriate adapter based on configuration.
    """

    def __init__(self, config: Dict[str, Any]):
        """
        Initialize event stream consumer.

        Args:
            config: Configuration dictionary with backend and connection settings
        """
        self.config = config
        self.backend = config.get("backend", "redis_streams")

        if self.backend == "redis_streams":
            redis_config = config.get("redis_streams", {})
            self.adapter = RedisStreamsAdapter(
                redis_url=redis_config.get("url", "redis://localhost:6379/1"),
                stream_name=redis_config.get("stream_name", "nlp-events"),
                consumer_group=redis_config.get("consumer_group", "stage3-embeddings"),
            )

        elif self.backend == "kafka":
            kafka_config = config.get("kafka", {})
            self.adapter = KafkaAdapter(
                kafka_brokers=kafka_config.get("brokers", "localhost:9092"),
                topic=kafka_config.get("topic", "nlp-document-events"),
                group_id=kafka_config.get("group_id", "stage3-embeddings"),
            )

        elif self.backend == "webhook":
            self.adapter = WebhookEventHandler()

        else:
            raise ValueError(f"Unsupported event backend: {self.backend}")

        logger.info(f"Initialized EventStreamConsumer with backend: {self.backend}")

    def consume(self) -> Iterator[ProcessedDocument]:
        """
        Consume events from the configured backend.

        Yields:
            ProcessedDocument objects
        """
        if hasattr(self.adapter, "consume"):
            yield from self.adapter.consume()
        else:
            logger.error(f"Backend {self.backend} does not support streaming consumption")
