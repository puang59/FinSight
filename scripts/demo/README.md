# Demo recording

`record_demo.py` drives the local app with Playwright, takes 2x screenshots with real timestamps and
writes an ffconcat list. To rebuild `docs/demo.gif`:

```bash
LLM_USE_CACHE=true uvicorn finsight.api.main:app --port 8080 &
API_URL=http://localhost:8080 streamlit run app/streamlit_app.py --server.headless true &
pip install playwright && playwright install chromium
python scripts/demo/record_demo.py /tmp/frames
ffmpeg -f concat -safe 0 -i /tmp/frames/list.ffconcat -vf "fps=10,scale=1800:-1:flags=lanczos" /tmp/seq/s%05d.png
gifski --fps 10 --width 1800 --quality 95 -o docs/demo.gif /tmp/seq/s*.png
```
