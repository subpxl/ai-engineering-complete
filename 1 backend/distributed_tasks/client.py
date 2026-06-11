from tasks import add
from celery.result import AsyncResult
from tasks import app

result = add.delay(10,20)

print("tasi submitted id ,",result.id)


answer = result.get(timeout=10)
print("answer",answer)

result = AsyncResult(result.id, app=app)
print(result.state)

if result.ready():
    print(result.result)