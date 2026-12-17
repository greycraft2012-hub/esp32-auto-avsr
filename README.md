# ESP32 Auto-AVSR Server

## Setup for Collaborators
1. Clone this repository:
   `git clone https://github.com && cd esp32-auto-avsr`
2. Clone Auto-AVSR and roll back to the AV-ASR commit:
   `git clone https://github.com`
   `cd auto_avsr && git checkout $(git log --grep="reduce package dependencies" --format=%P -n 1) && cd ..`
3. Create a virtual environment and install dependencies:
   `python3 -m venv venv && source venv/bin/activate`
   `pip install -r requirements.txt`
4. Place `avsr_base.pth` inside `models/avsr_base.pth`.
5. Run the server:
   `uvicorn main:app --host 0.0.0.0 --port 8000`
