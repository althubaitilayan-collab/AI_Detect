"""Run from the extracted handoff directory: python verify_member2_handoff.py"""
from PIL import Image
from member2_visual_inference import VisualDeepfakeDetector

detector = VisualDeepfakeDetector()
score = detector.predict_image(Image.new("RGB", (380, 380), (120, 110, 100)))
assert 0.0 <= score <= 1.0
print(f"HANDOFF CHECK PASSED: synthetic image P(fake)={score:.6f}")
print("Load/inference verification ONLY; not a model accuracy test.")
