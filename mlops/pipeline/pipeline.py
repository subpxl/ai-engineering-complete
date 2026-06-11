from src.ingestion import load_data
from src.validation import validation
from src.preprocess import preprocess,split
from src.train import train_model
from src.evaluate import evaluate
from src.register import register_model


def run_pipeline():
    df = load_data()
    validation(df)
    df = preprocess(df)
    X_train ,X_test,y_train,y_test = split(df)
    model = train_model(X_train,y_train)
    acc = evaluate(model,X_test,y_test)

    if acc > 0.7:
        register_model()

if __name__=="__main__":
    run_pipeline()