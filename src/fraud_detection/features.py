import pandas as pd


def make_features(X: pd.DataFrame) -> pd.DataFrame:
    return X.assign(
        is_transfer=(X["type"] == "TRANSFER").astype("int8"),
        hour=(X["step"] % 24).astype("int8"),
        amount_to_balance=(X["amount"] / (X["oldbalanceOrg"] + 1)).astype("float32"),
    )
