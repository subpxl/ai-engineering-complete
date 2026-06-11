import pika 


connection = pika.BlockingConnection(
    pika.ConnectionParameters("localhost")
)

channel = connection.channel()

channel.queue_declare(
    queue="messages",
        durable=True
)


for i in range(5):
    channel.basic_publish(
        exchange="",
        routing_key="messages",
        body="Order "+str(i)
)
print("order sent")
connection.close()