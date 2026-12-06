"""Read vs spontaneous speech, Kannada / Telugu / Hindi."""
LANGS = ("kannada", "telugu", "hindi")
# Train parquet shard counts in tinisoft/indicvoices-multilang-16k-random-customsplit
LANG_SHARDS = {"kannada": 4, "telugu": 4, "hindi": 3}
# On-disk train_set keys (legacy a/b/c/d) → report names.
SET_NAME = {
    "kannada": "K", "telugu": "T", "hindi": "H", "french": "F",
    "abc": "KTH", "d": "F", "abcd": "KTHF",
}

