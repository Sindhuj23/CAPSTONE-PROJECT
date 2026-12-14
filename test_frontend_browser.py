import asyncio
import base64
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
import websockets

ARTIFACTS_DIR = Path(r"C:\Users\mmany\.gemini\antigravity\brain\40d7859a-ff75-4e11-a679-915a312761f7")
PROJECT_ROOT = Path(__file__).resolve().parent
PYTHON_EXE = r"C:\Users\mmany\anaconda3\envs\skinclassifier\python.exe"
CHROME_EXE = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
TEST_IMG = PROJECT_ROOT / "test_images" / "ISIC_0024568.jpg"
TEST_IMG_2 = PROJECT_ROOT / "test_images" / "ISIC_0000003.jpg"

msg_id = 0
pending_requests = {}
event_listeners = []

async def send_cdp(ws, method, params=None):
    global msg_id
    msg_id += 1
    current_id = msg_id
    req = {"id": current_id, "method": method}
    if params:
        req["params"] = params
    fut = asyncio.get_event_loop().create_future()
    pending_requests[current_id] = fut
    await ws.send(json.dumps(req))
    return await fut

async def cdp_reader(ws):
    try:
        async for raw in ws:
            msg = json.loads(raw)
            if "id" in msg and msg["id"] in pending_requests:
                fut = pending_requests.pop(msg["id"])
                if not fut.done():
                    fut.set_result(msg)
            elif "method" in msg:
                for cb in list(event_listeners):
                    cb(msg)
    except asyncio.CancelledError:
        pass
    except Exception as e:
        pass

async def evaluate_js(ws, expr):
    res = await send_cdp(ws, "Runtime.evaluate", {
        "expression": expr,
        "returnByValue": True,
        "awaitPromise": True
    })
    rem_obj = res.get("result", {}).get("result", {})
    return rem_obj.get("value")

async def capture_screenshot(ws, filename):
    res = await send_cdp(ws, "Page.captureScreenshot", {
        "format": "png",
        "captureBeyondViewport": True
    })
    data = base64.b64decode(res["result"]["data"])
    out_path = ARTIFACTS_DIR / filename
    with open(out_path, "wb") as f:
        f.write(data)
    print(f"Screenshot captured: {out_path.name} ({len(data)} bytes)")
    return str(out_path)

async def main():
    print("=" * 60)
    print("STARTING BROWSER INTEGRATION TEST (CHROME HEADLESS + CDP)")
    print("=" * 60)

    # 1. Start uvicorn server in subprocess
    print("Starting Uvicorn backend server on http://127.0.0.1:8000 ...")
    env = os.environ.copy()
    server_proc = subprocess.Popen(
        [
            PYTHON_EXE, "-m", "uvicorn", "backend.main:app",
            "--host", "127.0.0.1", "--port", "8000"
        ],
        cwd=str(PROJECT_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True
    )

    # Wait for server health
    server_ready = False
    for i in range(30):
        try:
            req = urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=2)
            if req.status == 200:
                body = json.loads(req.read().decode())
                if body.get("status") == "healthy":
                    print(f"Server is healthy! Device: {body.get('device')}, Grad-CAM: {body.get('gradcam')}")
                    server_ready = True
                    break
        except Exception:
            pass
        time.sleep(1)

    if not server_ready:
        print("ERROR: Backend server did not become healthy in 30 seconds.")
        server_proc.terminate()
        sys.exit(1)

    # 2. Start Chrome Headless with Remote Debugging
    chrome_temp_dir = tempfile.mkdtemp(prefix="chrome_test_")
    cdp_port = 9222
    print(f"Starting Chrome headless with debugging port {cdp_port}...")
    chrome_proc = subprocess.Popen([
        CHROME_EXE,
        "--headless=new",
        f"--user-data-dir={chrome_temp_dir}",
        f"--remote-debugging-port={cdp_port}",
        "--disable-gpu",
        "--disable-extensions",
        "--no-first-run",
        "--no-default-browser-check",
        "--window-size=1280,1024",
        "about:blank"
    ])

    # Wait for CDP endpoint
    ws_url = None
    for i in range(15):
        try:
            req = urllib.request.urlopen(f"http://127.0.0.1:{cdp_port}/json", timeout=1)
            tabs = json.loads(req.read().decode())
            for t in tabs:
                if t.get("type") == "page" and not t.get("url", "").startswith("chrome-extension"):
                    ws_url = t["webSocketDebuggerUrl"]
                    print(f"CDP Page WebSocket connected: {ws_url} (target: {t.get('url')})")
                    break
            if ws_url:
                break
        except Exception:
            pass
        time.sleep(0.5)

    if not ws_url:
        print("ERROR: Could not connect to Chrome DevTools Protocol.")
        chrome_proc.terminate()
        server_proc.terminate()
        sys.exit(1)

    try:
        async with websockets.connect(ws_url, max_size=100_000_000) as ws:
            reader_task = asyncio.create_task(cdp_reader(ws))

            # Enable domains
            await send_cdp(ws, "Page.enable")
            await send_cdp(ws, "DOM.enable")
            await send_cdp(ws, "Runtime.enable")

            # Navigate to frontend
            target_url = "http://127.0.0.1:8000/app/"
            print(f"Navigating to {target_url}...")
            nav_res = await send_cdp(ws, "Page.navigate", {"url": target_url})
            print("Nav response:", nav_res)
            print("Current window.location.href:", await evaluate_js(ws, "window.location.href"))

            # Wait for document.readyState == "complete"
            for _ in range(20):
                await asyncio.sleep(0.5)
                state = await evaluate_js(ws, "document.readyState")
                loc = await evaluate_js(ws, "window.location.href")
                print(f"State: {state}, Loc: {loc}")
                if state == "complete" and loc.startswith("http"):
                    print("Page readyState is complete!")
                    break
            await asyncio.sleep(1.0)

            # Test 1: Initial page load
            title = await evaluate_js(ws, "document.title")
            heading = await evaluate_js(ws, "document.querySelector('h1').textContent")
            print(f"Page Title: '{title}', Heading: '{heading}'")
            assert "DermaScan AI" in title, "Title mismatch"
            assert "Skin Disease Classification" in heading, "Heading mismatch"
            await capture_screenshot(ws, "phase2_01_initial_page_load.png")

            # Test 2: Select valid test image (ISIC_0024568.jpg)
            print(f"Uploading test image: {TEST_IMG.name}...")
            doc = await send_cdp(ws, "DOM.getDocument")
            root_id = doc["result"]["root"]["nodeId"]
            input_node = await send_cdp(ws, "DOM.querySelector", {
                "nodeId": root_id,
                "selector": "#imageInput"
            })
            input_id = input_node["result"]["nodeId"]

            await send_cdp(ws, "DOM.setFileInputFiles", {
                "nodeId": input_id,
                "files": [str(TEST_IMG.resolve())]
            })
            # Dispatch change event
            await evaluate_js(ws, "document.getElementById('imageInput').dispatchEvent(new Event('change'))")
            await asyncio.sleep(1.0)

            preview_displayed = await evaluate_js(ws, "document.getElementById('previewContainer').style.display")
            btn_disabled = await evaluate_js(ws, "document.getElementById('predictBtn').disabled")
            status_text = await evaluate_js(ws, "document.getElementById('statusMessage').textContent")
            print(f"Preview display: '{preview_displayed}', Button disabled: {btn_disabled}, Status: '{status_text}'")
            assert preview_displayed == "block", "Preview not displayed"
            assert btn_disabled is False, "Predict button should be enabled"
            await capture_screenshot(ws, "phase2_02_image_selected_preview.png")

            # Test 3: Click 'Analyze Image' -> verify /predict and /explain
            print("Clicking 'Analyze Image' button...")
            await evaluate_js(ws, "document.getElementById('predictBtn').click()")

            # Wait for prediction and Grad-CAM results (polling up to 30s)
            print("Waiting for inference and Grad-CAM generation...")
            analysis_complete = False
            for step in range(30):
                await asyncio.sleep(1.0)
                is_explain_visible = await evaluate_js(ws, "!document.getElementById('explainCard').hidden")
                has_heatmap = await evaluate_js(ws, "document.getElementById('explainHeatmapImg').src.startsWith('data:image/png;base64,')")
                disease = await evaluate_js(ws, "document.getElementById('diseaseName').textContent")
                score = await evaluate_js(ws, "document.getElementById('scoreValue').textContent")
                if is_explain_visible and has_heatmap and disease != "--":
                    analysis_complete = True
                    print(f"Analysis complete at step {step + 1}s!")
                    print(f"Predicted Disease: '{disease}'")
                    print(f"Top Score: '{score}'")
                    print(f"Explainability Card Visible: {is_explain_visible}")
                    heatmap_src = await evaluate_js(ws, "document.getElementById('explainHeatmapImg').src")
                    print(f"Heatmap data URI length: {len(heatmap_src)}")
                    break

            assert analysis_complete, "Analysis did not complete within timeout"
            assert "Melanocytic Nevi" in disease, f"Expected Melanocytic Nevi, got {disease}"
            assert "99.98%" in score, f"Expected 99.98%, got {score}"
            await capture_screenshot(ws, "phase2_03_prediction_and_gradcam_overlay.png")

            # Test 4: Opacity slider interaction
            print("Testing opacity slider interaction (setting to 40%)...")
            await evaluate_js(ws, """
                const slider = document.getElementById('opacitySlider');
                slider.value = 40;
                slider.dispatchEvent(new Event('input'));
            """)
            await asyncio.sleep(0.5)
            opacity_val_text = await evaluate_js(ws, "document.getElementById('opacityValue').textContent")
            heatmap_opacity = await evaluate_js(ws, "document.getElementById('explainHeatmapImg').style.opacity")
            print(f"Opacity label: '{opacity_val_text}', Heatmap style opacity: '{heatmap_opacity}'")
            assert opacity_val_text == "40%", f"Expected 40%, got {opacity_val_text}"
            assert heatmap_opacity == "0.4", f"Expected 0.4, got {heatmap_opacity}"
            await capture_screenshot(ws, "phase2_04_gradcam_opacity_40_percent.png")

            # Test 5: Selecting a second image clears previous prediction and explanation
            print("Testing second image upload (clearing previous results)...")
            await send_cdp(ws, "DOM.setFileInputFiles", {
                "nodeId": input_id,
                "files": [str(TEST_IMG_2.resolve())]
            })
            await evaluate_js(ws, "document.getElementById('imageInput').dispatchEvent(new Event('change'))")
            await asyncio.sleep(0.5)

            explain_hidden_after_new_img = await evaluate_js(ws, "document.getElementById('explainCard').hidden")
            result_hidden_after_new_img = await evaluate_js(ws, "document.getElementById('resultContent').hidden")
            empty_state_visible = await evaluate_js(ws, "!document.getElementById('emptyState').hidden")
            print(f"Explain card hidden: {explain_hidden_after_new_img}, Result hidden: {result_hidden_after_new_img}, Empty state visible: {empty_state_visible}")
            assert explain_hidden_after_new_img is True, "Explain card should be hidden when new image selected"
            assert result_hidden_after_new_img is True, "Result content should be hidden when new image selected"
            assert empty_state_visible is True, "Empty state should be visible"
            await capture_screenshot(ws, "phase2_05_second_image_resets_results.png")

            # Test 6: Invalid file type rejection
            print("Testing invalid file type rejection...")
            dummy_txt = PROJECT_ROOT / "dummy_test.txt"
            dummy_txt.write_text("Not an image file")
            await send_cdp(ws, "DOM.setFileInputFiles", {
                "nodeId": input_id,
                "files": [str(dummy_txt.resolve())]
            })
            await evaluate_js(ws, "document.getElementById('imageInput').dispatchEvent(new Event('change'))")
            await asyncio.sleep(0.5)

            err_status = await evaluate_js(ws, "document.getElementById('statusMessage').textContent")
            btn_disabled_after_err = await evaluate_js(ws, "document.getElementById('predictBtn').disabled")
            print(f"Error status text: '{err_status}', Predict button disabled: {btn_disabled_after_err}")
            assert "Invalid file type" in err_status, f"Expected invalid file type error, got '{err_status}'"
            assert btn_disabled_after_err is True, "Button should be disabled on invalid file"
            await capture_screenshot(ws, "phase2_06_invalid_file_error.png")
            dummy_txt.unlink(missing_ok=True)

            print("=" * 60)
            print("ALL BROWSER INTEGRATION TESTS PASSED SUCCESSFULLY!")
            print("=" * 60)

    finally:
        print("Cleaning up processes...")
        if 'reader_task' in locals() and not reader_task.done():
            reader_task.cancel()
        chrome_proc.terminate()
        server_proc.terminate()
        try:
            shutil.rmtree(chrome_temp_dir, ignore_errors=True)
        except Exception:
            pass

if __name__ == "__main__":
    asyncio.run(main())
