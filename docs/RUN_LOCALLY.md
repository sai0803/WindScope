# Run WindScope on your laptop (step by step)

## Windows

1. Install Python 3.12 from https://www.python.org/downloads/ . On the first screen tick "Add python.exe to PATH".
2. Right-click the WindScope zip, choose Extract All, and open the extracted windscope folder (the one with README.md in it).
3. Click the address bar of that folder window, type `cmd` and press Enter. A black window opens in the right folder.
4. Set up, once. Paste these one at a time:

       python -m venv .venv
       .venv\Scripts\activate
       pip install -r requirements.txt

5. Free Groq key, once: sign in at https://console.groq.com/keys , click Create API Key, and copy it. Then:

       copy .streamlit\secrets.toml.example .streamlit\secrets.toml
       notepad .streamlit\secrets.toml

   Replace gsk_... with your key, keep the quotes, save and close. This file never goes to GitHub.
6. Start the app: `streamlit run streamlit_app.py` . Your browser opens it. Press Ctrl + C in the black window to stop.

Next time do step 3, then `.venv\Scripts\activate`, then step 6.

## Mac

You need about 15 minutes. Nothing here costs money.

## 1. Install Python (once)

1. Open Terminal: press Cmd + Space, type Terminal, press Enter.
2. Type `python3 --version` and press Enter.
   - If it prints Python 3.10 or newer, go to step 2.
   - Otherwise download the macOS installer from https://www.python.org/downloads/ , open it and click through.
     Then close and reopen Terminal.

## 2. Get the code

Either unzip windscope_v4_1.zip into your Documents folder (double-click the zip), or clone it:

    cd ~/Documents
    git clone https://github.com/sai0803/WindScope.git windscope

Then go into the folder:

    cd ~/Documents/windscope

## 3. Create a virtual environment and install packages (once)

    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

The prompt now starts with (.venv). The install takes a few minutes.

Optional check that everything works:

    pytest -q

## 4. Get a free Groq API key (once, for the AI features only)

1. Go to https://console.groq.com and sign up with Google or email. No card is needed.
2. Click API Keys in the left menu, then Create API Key. Give it a name such as windscope and click Submit.
3. Copy the key (it starts with gsk_). It is shown only once.

## 5. Put the key in place (once)

In Terminal, inside the windscope folder:

    cp .streamlit/secrets.toml.example .streamlit/secrets.toml
    open -e .streamlit/secrets.toml

TextEdit opens. Replace gsk_... with your key, keeping the quotes, then save (Cmd + S) and close.
This file is git-ignored, so the key never goes to GitHub.

## 6. Run the app

    streamlit run streamlit_app.py

Your browser opens http://localhost:8501. Pick one of the two tools in the left sidebar. Both start on made-up
demo data; upload your own files in the sidebar. On your own laptop the files stay on your laptop.

To stop the app press Ctrl + C in Terminal. Next time you only need:

    cd ~/Documents/windscope
    source .venv/bin/activate
    streamlit run streamlit_app.py

## 7. Put the key in Streamlit Cloud (for the public demo)

1. Go to https://share.streamlit.io and open your WindScope app (or click Create app: repository sai0803/WindScope,
   branch main, main file streamlit_app.py).
2. Click the three dots next to the app, then Settings, then Secrets.
3. Paste one line: `GROQ_API_KEY = "gsk_your_key"` and click Save. The app restarts with AI enabled.

Never upload client files to the public app. Use your laptop for those.

## Moving to a newer version

Your key and everything the model learned from your masts can be kept. The learned masts are in ~/.windscope, outside this folder,
so there is nothing to do for them. Copy the key from the old folder, for example:

    cp ~/windscope_v4/.streamlit/secrets.toml ~/windscope_v4_1/.streamlit/

## Which files each tool reads

- Mast data: NRG SymphoniePRO text, the older NRG Symphonie Data Retriever text, Windographer or Campbell text, CSV, Excel.
  Select several monthly files at once to join them. Raw .rld and .rwd files must be exported to text in NRG's software first.
- If a sensor is not recognised, set its kind and height in the Sensors tab.
- PARK results: text, CSV or Excel, on any sheet, with a label column and Result + Efficiency or Gross + Wake loss.
- Power curves: CSV, text or Excel with a wind speed and a power column, in kW, MW or W.

## Free-tier limits

Groq's free tier allows a limited number of tokens per minute. The app waits and retries on its own. If it still says the limit was
reached, wait a minute and click again.
