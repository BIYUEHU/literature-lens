import textstat

text = """
Python is an interpreted, high-level and general-purpose programming language.
Python's design philosophy emphasizes code readability with its notable use of significant whitespace.
"""

print("Flesch Reading Ease:", textstat.flesch_reading_ease(text))
print("SMOG Index:", textstat.smog_index(text))
print("Dale-Chall score:", textstat.dale_chall_readability_score(text))
print("Avg sentence length:", textstat.avg_sentence_length(text))
print("Avg syllables per word:", textstat.avg_syllables_per_word(text))
