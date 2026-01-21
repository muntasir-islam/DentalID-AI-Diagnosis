from fastapi import FastAPI, File, UploadFile, Request, Form
from fastapi.responses import HTMLResponse, Response, JSONResponse
from fastapi.templating import Jinja2Templates
from ultralytics import YOLO
import cv2
import numpy as np
from weasyprint import HTML
import base64
from datetime import datetime

app = FastAPI()
templates = Jinja2Templates(directory="templates")

# Load Model (Fallback if missing)
try:
    model = YOLO("model.pt")
except:
    model = YOLO("yolov8n.pt")

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/api/analyze")
async def analyze_api(file: UploadFile = File(...)):
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    results = model(img)
    annotated_frame = results[0].plot()
    _, buffer = cv2.imencode(".jpg", annotated_frame)
    img_str = base64.b64encode(buffer).decode('utf-8')

    boxes = results[0].boxes.cls.tolist()
    confs = results[0].boxes.conf.tolist()
    names = model.names
    
    stats = {}
    for box in boxes:
        label = names[int(box)]
        stats[label] = stats.get(label, 0) + 1
    
    avg_conf = sum(confs) / len(confs) if confs else 0.0

    return JSONResponse(content={
        "image": f"data:image/jpeg;base64,{img_str}",
        "stats": stats,
        "confidence": f"{avg_conf*100:.1f}%",
        "total_issues": len(boxes)
    })

@app.post("/api/report")
async def generate_report(request: Request, image_data: str = Form(...), stats: str = Form(...)):
    import json
    stats_dict = json.loads(stats)
    data = {
        "request": request, 
        "date": datetime.now().strftime("%Y-%m-%d"), 
        "image_data": image_data.split(",")[1], 
        "detections": stats_dict
    }
    # Simple Template for Report
    html_content = f"""
    <html><body style="font-family:sans-serif; padding:40px;">
        <h1 style="color:#0066ff;">Dental Diagnosis Report</h1>
        <p>Date: {data['date']}</p>
        <img src="data:image/jpeg;base64,{data['image_data']}" style="max-width:100%;">
        <h3>Findings:</h3>
        <ul>{''.join([f'<li>{k}: {v}</li>' for k,v in data['detections'].items()])}</ul>
    </body></html>
    """
    pdf_bytes = HTML(string=html_content).write_pdf()
    return Response(content=pdf_bytes, media_type="application/pdf", headers={"Content-Disposition": "attachment; filename=Report.pdf"})
