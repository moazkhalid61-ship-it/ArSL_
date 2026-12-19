"""كل المسارات هنا. حط فولدرات الداتا جوه فولدر Project جنب الملفات دي."""
from pathlib import Path
ROOT = Path(__file__).parent
LETTERS_DIR = ROOT / "ArASL_Database_54K_Final"     # فولدر لكل حرف
WORDS_DIR   = ROOT / "01" / "01"                    # جواه train/ و test/
LABELS_XLSX = ROOT / "KARSL-502_Labels.xlsx"
MODELS = ROOT / "models"; MODELS.mkdir(exist_ok=True)
REPORTS = ROOT / "reports"; REPORTS.mkdir(exist_ok=True)
IMG, SEQ, FEAT = 64, 30, 153
# اسم الفولدر -> (الحرف بالعربي, الاسم بالإنجليزي). عدّل لو لقيت حرف غلط (ya/yaa مثلًا)
LETTERS = {"ain":("ع","Ain"),"al":("ال","Al"),"aleff":("أ","Alef"),"bb":("ب","Baa"),"dal":("د","Dal"),
"dha":("ظ","Dha"),"dhad":("ض","Dad"),"fa":("ف","Fa"),"gaaf":("ق","Qaf"),"ghain":("غ","Ghain"),
"ha":("ه","Ha"),"haa":("ح","Hah"),"jeem":("ج","Jeem"),"kaaf":("ك","Kaf"),"khaa":("خ","Khaa"),
"la":("لا","Lam-Alef"),"laam":("ل","Lam"),"meem":("م","Meem"),"nun":("ن","Nun"),"ra":("ر","Ra"),
"saad":("ص","Sad"),"seen":("س","Seen"),"sheen":("ش","Sheen"),"ta":("ط","Ta"),"taa":("ت","Taa"),
"thaa":("ث","Thaa"),"thal":("ذ","Thal"),"toot":("ة","Taa Marbuta"),"waw":("و","Waw"),
"ya":("ى","Alef Maqsura"),"yaa":("ي","Yaa"),"zay":("ز","Zay")}
