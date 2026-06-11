from sagemaker.sklearn.estimator import SKLearn


estimator = SKLearn(
    entry_point="train.py",
    role="dummy-role",
    instance_type="local",
    framework_version="1.0-1",
)

predictor = estimator.deploy(
    initial_instance_count=1,
    instance_type="local",
    entry_point="inference.py"
)

estimator.fit({"training": "file://./"})

result = predictor.predict([
    {"feature1": 2, "feature2": 3}
])

print(result)   