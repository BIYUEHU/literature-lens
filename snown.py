from snownlp import SnowNLP
import textstat as ts
import re
from typing import Any

textstat: Any = ts


def analyze_text(filepath):
    with open(filepath, "r", encoding="utf-8") as f:
        text = f.read().strip()

    # 自动分句（按中文标点+英文句号感叹号问号）
    sentences = re.split(r"[。！？!?]", text)
    sentences = [s.strip() for s in sentences if s.strip()]

    # 情感分析取平均
    sentiments = []
    for s in sentences:
        score = SnowNLP(s).sentiments
        sentiments.append(score)
    avg_sentiment = sum(sentiments) / len(sentences) if sentences else 0

    # 可读性分析
    flesch = textstat.flesch_reading_ease(text)
    smog = textstat.smog_index(text)
    dale = textstat.dale_chall_readability_score(text)
    avg_sent_len = textstat.avg_sentence_length(text)
    avg_syllables = textstat.avg_syllables_per_word(text)

    return {
        "sentence_count": len(sentences),
        "avg_sentiment": avg_sentiment,
        "flesch_reading_ease": flesch,
        "smog_index": smog,
        "dale_chall_score": dale,
        "avg_sentence_length": avg_sent_len,
        "avg_syllables_per_word": avg_syllables,
    }


if __name__ == "__main__":
    filepath = "texts/创作/2近期/41.传达的勇气和可悲的现实主义者——重玩「想要传达给你的爱恋」有感.txt"
    results = analyze_text(filepath)
    for k, v in results.items():
        print(f"{k}: {v}")
