"""Write and check submission.csv against the competition's rejection rules."""

import pandas as pd


def write_submission(df, path):
    df[["molecule_id", "smiles"]].to_csv(path, index=False)
    return path


def check_submission(path_or_df, expected_ids=None, k=25):
    """Return a list of problems (empty = valid)."""
    df = pd.read_csv(path_or_df) if not isinstance(path_or_df, pd.DataFrame) else path_or_df
    problems = []
    for col in ("molecule_id", "smiles"):
        if col not in df.columns:
            problems.append(f"missing column: {col}")
    if problems:
        return problems
    if df.empty:
        problems.append("submission is empty")
    if df["molecule_id"].isna().any() or df["smiles"].isna().any():
        problems.append("null values present")
    if df["molecule_id"].duplicated().any():
        problems.append(f"{int(df['molecule_id'].duplicated().sum())} repeated molecule_id")
    n_guess = df["smiles"].fillna("").astype(str).str.split(";").map(len)
    if (n_guess > k).any():
        problems.append(f"{int((n_guess > k).sum())} rows with more than {k} guesses")
    if (df["smiles"].fillna("").astype(str).str.strip() == "").any():
        problems.append("empty smiles field")
    if expected_ids is not None:
        exp, got = set(expected_ids), set(df["molecule_id"])
        if exp - got:
            problems.append(f"{len(exp - got)} molecule_id missing")
        if got - exp:
            problems.append(f"{len(got - exp)} unexpected molecule_id")
    return problems
