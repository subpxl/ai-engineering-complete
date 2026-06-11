
def validation(df):
    # The raw CSV uses "Churn?" as the label column
    assert "Churn?" in df.columns or "target" in df.columns, \
        "Missing label column — expected 'Churn?' or 'target'"
    assert df.isnull().sum().sum() < len(df) * len(df.columns) * 0.5, \
        "Too many missing values"
    return True
