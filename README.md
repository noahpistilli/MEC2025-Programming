# Old M.A.C. (Multifaceted Agricultural Consultant)
## L33TCode Demons
### Noah Pistilli, Mohamed Abdu, Julian Reyes

## Overview
This program is created to assist farmers in planting crops that are the most sustainable for a certain environment, while also maximizing yield.

A PyTorch model is trained using provided datasets (Crop data and previous year soil data). Using the various data points for crops previously grown in a soil (nutrients, precipitation, yield), the model can then predict the yield in tons/hectres for a specific plant in a specific soil. This is done using the current condiitons dataset.

At runtime, this predicted data is determined, then stored in memory for later use. This data is passed through a Flask server, where the Jinja2 template parses it and displays it in a visually appeasing way.

The webapp shows the best crop to grow per soil, determined by the yield and sustainability score (water and fertilizer efficiency). Farmers can then click on a specific field to view the rankings for each crop.

## Running Instructions
Old M.A.C. has been tested on Python 3.12. It is suggested you use the same version at is it untested on others.

1. Install the dependencies using `pip install -r requirements.txt`.
2. Place your datasets in the `datasets` folder.
3. To train the model, run `python -m model.train`.
4. To start the web server, either run `python app.py` or `flask run -h HOST -p PORT`

## Dependency List
Old M.A.C. would not be possible without these packages:
* Pandas
* Flask
* Word2Number
* Torch
* Torchvision
* Scikit-Learn
* Numpy

## Citations
[1] Metropolitan Engineering Competition,  MEC 2025: Programming Abstract. 2025. Available: https://www.metengcomp.ca/MEC%202025_%20Programming%20Abstract.pdf

[2] NumPy team, NumPy API Reference. 2025. Available: https://numpy.org/doc/stable/reference/index.html

[3] PyTorch Foundation, PyTorch Documentation. 2025. Available: https://docs.pytorch.org/docs/stable/index.html

[4] NumFOCUS Inc , Pandas Documentation. 2025. Available: https://pandas.pydata.org/docs/

[5] Pallets, Flask API Reference. 2025. Available: https://flask.palletsprojects.com/en/stable/api/

[6] Tailwind Labs Inc, Tailwind API. 2025. Available: https://tailwindcss.com/docs/installation/using-vite

NOTE: Google Gemini was used to assist us in determining what rows were corrupt and what was causing it.