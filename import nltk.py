import nltk
import cv2
import pytesseract
from pytesseract import Output
import Levenshtein
from wordfreq import top_n_list, word_frequency

# Tải từ điển (cài 1 lần)
nltk.download('words')

# Thiết lập đường dẫn Tesseract (Windows)
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

# Dùng 50k từ phổ biến nhất thay vì toàn bộ nltk.words
english_words = set(top_n_list("en", 50000))

# --- Hàm gợi ý thông minh ---
def smart_suggestion(word, dictionary):
    word = word.lower()
    candidates = [w for w in dictionary if abs(len(w) - len(word)) <= 2]

    best_score = float('inf')
    best_word = word

    for cand in candidates:
        dist = Levenshtein.distance(word, cand.lower())
        norm_dist = dist / max(len(word), len(cand))  # chuẩn hoá theo độ dài
        freq = word_frequency(cand.lower(), 'en')
        score = norm_dist - (freq * 5)  # cân bằng giữa khoảng cách & độ phổ biến
        if score < best_score:
            best_score = score
            best_word = cand
    return best_word, best_score

# --- Tiền xử lý ảnh ---
def preprocess_image(path):
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Không tìm thấy ảnh: {path}")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    thresh = cv2.adaptiveThreshold(gray, 255,
                                   cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY, 15, 8)
    return img, thresh

# --- OCR + Spellcheck ---
def spellcheck_ocr(image_path, output_path="correction_improved.png"):
    img, thresh = preprocess_image(image_path)

    custom_config = r'--oem 3 --psm 6'
    data = pytesseract.image_to_data(thresh, output_type=Output.DICT, config=custom_config)

    img_out = img.copy()

    for i in range(len(data['text'])):
        word = data['text'][i].strip()
        if not any(c.isalpha() for c in word) or len(word) <= 1:
            continue

        x, y, w, h = data['left'][i], data['top'][i], data['width'][i], data['height'][i]
        word_lower = word.lower()

        # lấy confidence an toàn
        try:
            conf = int(data['conf'][i])
        except:
            conf = 0

        # Nếu không có trong từ điển hoặc OCR tự tin thấp thì gợi ý
        if (word_lower not in english_words) or (conf < 70):
            suggestion, _ = smart_suggestion(word, english_words)
            color = (0, 0, 255)  # đỏ: từ sai
            cv2.putText(img_out, word, (x, y - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            cv2.putText(img_out, f"→ {suggestion}", (x, y + h + 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        else:
            color = (0, 255, 0)  # xanh: từ đúng
            cv2.putText(img_out, word, (x, y - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        cv2.rectangle(img_out, (x, y), (x + w, y + h), color, 2)

    # Lưu và hiển thị kết quả
    cv2.imshow("Correction Result", img_out)
    cv2.imwrite(output_path, img_out)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

# --- Chạy thử ---
if __name__ == "__main__":
    spellcheck_ocr(r"D:\NCKH\DACN.png")
