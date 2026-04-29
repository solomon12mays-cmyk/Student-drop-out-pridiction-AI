# test_flask.py
from flask import Flask
app = Flask(__name__)

@app.route('/')
def hello():
    return '<h1>Flask is working!</h1><p>If you see this, Flask runs correctly.</p>'

if __name__ == '__main__':
    app.run(debug=True, port=5000)