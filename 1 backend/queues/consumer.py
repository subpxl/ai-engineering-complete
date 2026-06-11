import pika

connection = pika.BlockingConnection(
    pika.ConnectionParameters("localhost")
)

channel = connection.channel()

channel.queue_declare(
    queue="messages",
    durable=True
)

def callback(ch, method, properties, body):
    print("received:", body.decode())

    ch.basic_ack(
        delivery_tag=method.delivery_tag
    )

channel.basic_consume(
    queue="messages",
    on_message_callback=callback,
    auto_ack=False
)

print("waiting")
channel.start_consuming()