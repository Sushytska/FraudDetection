import polars as pl

from fraud_detection import config


def load_raw(path=config.DATA_PATH) -> pl.DataFrame:
    return pl.read_parquet(path)  # paysim_tc: step, type, amount, oldbalanceOrg,
    # newbalanceOrig, oldbalanceDest, newbalanceDest, isFraud


def time_split(df: pl.DataFrame):
    train = df.filter(pl.col("step") <= config.SPLIT_STEP)
    test = df.filter(pl.col("step") > config.SPLIT_STEP)

    cut = train["step"].quantile(config.VAL_QUANTILE)
    tr = train.filter(pl.col("step") <= cut)
    va = train.filter(pl.col("step") > cut)

    return tr, va, test


def to_xy(df: pl.DataFrame):
    X = df.select(config.RAW_INPUT_COLUMNS).to_pandas()
    y = df[config.TARGET].to_numpy()
    return X, y
