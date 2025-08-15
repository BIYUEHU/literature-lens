from src.common import OutputStyle


ROOT_FOLDER: str = "texts"
OUTPUT_ROOT: str = "results"
FONT_PATH: str = "assets/NotoSansSC-Regular.ttf"
VALID_EXTS: tuple[str, ...] = (".txt", ".md")
MIN_LEN_FOR_INCLUDE: int = 10

OUTPUT_STYLE: OutputStyle = OutputStyle.Hierarchical
FLAT_SEP: str = "."
CLEAN_RESULTS: bool = True
CANDIDATE_STOPWORDS_TOPN: int = 200
STOPWORD_THRESHOLD: float = 0.12
ENABLE_STAT_FILES: bool = True
ANALYZER_WORDS_TOPN: int = 50

STOPWORDS: set[str] = set(
    [
        "的",
        "了",
        "是",
        "和",
        "我",
        "在",
        "就",
        "不",
        "也",
        "与",
        "你",
        "他",
        "她",
        "啊",
        "吗",
        "呢",
        "都",
        "而",
        "被",
        "很",
        "那",
        "这",
        "有",
        "之",
        "为",
        "其",
    ]
)
