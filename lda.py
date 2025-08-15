from gensim import corpora, models
import jieba

with open(
    "texts/创作/2近期/40.2024年度视觉小说游玩总结.txt", "r", encoding="utf-8"
) as f:
    data = f.read()

words = jieba.lcut(data)
dictionary = corpora.Dictionary([words])  # 创建词典
corpus = [dictionary.doc2bow(words)]  # 转换为BOW格式
lda = models.LdaModel(corpus, id2word=dictionary, num_topics=2, passes=10)


# dictionary = corpora.Dictionary(corpus)

lda = models.LdaModel(corpus, id2word=dictionary, num_topics=2, passes=10)

# 输出主题
for idx, topic in lda.print_topics(num_words=5):
    print(f"主题 {idx}: {topic}")
