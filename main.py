from  flask import Flask, render_template, request
from transformers import pipeline,AutoTokenizer, AutoModelForCausalLM
import re

sentiment_analyzer = pipeline("sentiment-analysis", model="blanchefort/rubert-base-cased-sentiment")

tokenizer = AutoTokenizer.from_pretrained("sberbank-ai/rugpt3medium_based_on_gpt2")
model = AutoModelForCausalLM.from_pretrained("sberbank-ai/rugpt3medium_based_on_gpt2")


app = Flask(__name__)

def extract_film_title(generated_text: str) -> str:
    if not generated_text:
        return ""
    
    m=re.search(r'"([^"]{2,100})"',generated_text)
    if m:
        return m.group(1).strip()
    return generated_text


def generate_recommendation(mood):
    prompt = (f"ИИ посоветуй только один популсярный фильм для мурмалдасика, у которого настроение {mood}"
              f"ИИ напиши только название фильма, без описания и комментариев")
    inputs = tokenizer(prompt, return_tensors="pt")
    outputs = model.generate(
        **inputs,
        max_length = 70,
        do_sample = True,
        top_p=0.7,
        temperature = 0.5,
        num_return_sequences = 1
    )
    text = tokenizer.decode(outputs[0], slip_special_tokens = True)
    return text[len(prompt):].strip()

@app.route("/", methods = ["GET", "POST"])
def index():
    recommendation = ""
    user_text = ""

    if  not request.method == "POST":
        return render_template("index.html")
    else:
        user_text = request.form["message"]

        result = sentiment_analyzer(user_text)[0]
        label = result["label"]

        if label == "POSITIVE":
            mood = "Хорошее"
        elif label == "NEGATIVE":
            mood ="Плохое"
        else:
            mood = "нейтральное"
        ai_text = extract_film_title(generate_recommendation(mood))
        label = f"Настроение: {mood}. "
        recommendation = f"Рекомендация: {ai_text}"
        return render_template("index.html", label =  label , recommendation = recommendation, user_text=user_text)



    

if __name__== "__main__":
    app.run(debug=True) 
    