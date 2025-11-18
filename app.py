from flask import Flask, render_template
from model.trained_model import init_model

app = Flask(__name__)
predictor = init_model()


@app.route("/field/<field_id>")
def view_field(field_id):
    return render_template("view_field.html", field=field_id, crops=predictor[field_id])

@app.route('/')
def index():
    return render_template('index.html', fields=predictor)


if __name__ == '__main__':
    app.run(host="::", port=80, debug=True)