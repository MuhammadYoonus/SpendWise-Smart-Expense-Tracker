
from functools import lru_cache

from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report


# Labeled training examples
TRAINING_DATA = {
    "Food": [
        "pizza for dinner",
        "rice and curry lunch",
        "chicken kottu",
        "restaurant meal",
        "coffee at cafe",
        "milk tea",
        "breakfast buns",
        "grocery vegetables",
        "supermarket food",
        "takeaway noodles",
        "bakery bread",
        "fried rice",
        "pizza hut delivery",
        "keells supermarket groceries",
        "cargills food city shopping",
        "lunch packet",
        "short eats from bakery",
    ],
    "Transport": [
        "bus ticket",
        "train fare",
        "tuk tuk ride",
        "motorbike fuel",
        "petrol station",
        "diesel refill",
        "parking fee",
        "taxi fare",
        "uber ride",
        "pickme taxi",
        "highway toll",
        "monthly bus pass",
        "sri lanka railways season pass",
        "pickme three wheeler",
        "expressway toll payment",
        "train season pass",
        "motorcycle service",
    ],
    "Education": [
        "university textbook",
        "notebook for class",
        "exam registration fee",
        "online programming course",
        "tuition class payment",
        "stationery for studies",
        "printing lecture notes",
        "school supplies",
        "campus library fine",
        "workshop enrollment",
        "data science course",
        "university photocopies",
        "semester tuition payment",
        "udemy coding class",
        "ielts preparation course",
        "school term fees",
        "campus enrollment fees",
    ],
    "Shopping": [
        "new trousers",
        "shirt purchase",
        "sports shoes",
        "phone case",
        "wireless headphones",
        "clothing store",
        "new backpack",
        "watch purchase",
        "online shopping order",
        "new wallet",
        "sunglasses purchase",
        "laptop sleeve",
        "daraz electronics delivery",
        "bluetooth earphones",
        "usb charger",
        "phone accessories",
        "sandals from shoe store",
    ],
    "Bills": [
        "electricity bill",
        "water bill",
        "internet bill",
        "mobile phone recharge",
        "wifi subscription",
        "home rent",
        "gas bill",
        "phone package renewal",
        "broadband payment",
        "utility payment",
        "cable tv bill",
        "monthly apartment rent",
        "ceb electricity payment",
        "dialog mobile data reload",
        "water board utility charge",
        "slt fibre connection",
        "mobitel prepaid top up",
    ],
    "Health": [
        "hospital consultation",
        "pharmacy medicine",
        "doctor appointment",
        "dental treatment",
        "medical checkup",
        "blood test",
        "clinic bill",
        "prescription tablets",
        "eye checkup",
        "health insurance premium",
        "physiotherapy session",
        "hospital lab test",
        "asiri hospital doctor channelling",
        "dentist appointment",
        "medical laboratory fees",
        "medical consultation charges",
        "prescription refill",
    ],
    "Entertainment": [
        "cinema ticket",
        "movie night",
        "netflix subscription",
        "video game purchase",
        "gaming subscription",
        "concert ticket",
        "theme park visit",
        "music festival ticket",
        "amusement park admission",
        "bowling game",
        "streaming subscription",
        "sports match ticket",
        "scope movie tickets",
        "spotify music membership",
        "playstation console game",
        "live comedy show",
        "disney streaming plan",
    ],
    "Other": [
        "charity donation",
        "birthday gift",
        "bank charge",
        "postage fee",
        "repair charges",
        "cleaning supplies",
        "miscellaneous expense",
        "personal donation",
        "transfer fee",
        "courier delivery",
        "annual membership fee",
        "unexpected expense",
        "atm cash withdrawal charge",
        "temple donation",
        "charitable contribution",
        "bank account service fee",
        "postal parcel shipment",
    ],
}


def get_training_data():
    descriptions = []
    categories = []

    for category, examples in TRAINING_DATA.items():
        for example in examples:
            descriptions.append(example)
            categories.append(category)

    return descriptions, categories


def build_pipeline():
    return Pipeline([
        (
            "tfidf",
            FeatureUnion([
                ("words", TfidfVectorizer(ngram_range=(1, 2))),
                ("characters", TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5)
                )),
            ])
        ),
        (
            "classifier",
            LogisticRegression(
                C=4.0,
                max_iter=2000,
                class_weight="balanced",
                random_state=42
            )
        )
    ])


@lru_cache(maxsize=1)
def train_model():
    descriptions, categories = get_training_data()

    model = build_pipeline()
    model.fit(descriptions, categories)

    return model


def predict_category(description):
    description = (description or "").strip()
    if not description:
        return None, 0.0

    model = train_model()

    features = model.named_steps["tfidf"].transform([description])
    if features.nnz == 0:
        return "Other", 0.0

    probabilities = model.named_steps["classifier"].predict_proba(features)[0]

    best_index = probabilities.argmax()

    category = model.classes_[best_index]
    score = float(probabilities[best_index])

    return category, score


def evaluate_model():
    descriptions, categories = get_training_data()

    X_train, X_test, y_train, y_test = train_test_split(
        descriptions,
        categories,
        test_size=0.25,
        random_state=42,
        stratify=categories
    )

    model = build_pipeline()
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    print(classification_report(
        y_test,
        predictions,
        zero_division=0
    ))


if __name__ == "__main__":
    evaluate_model()
