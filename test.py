import onnxruntime as ort

sess = ort.InferenceSession(r"E:\TCL\行为检测\detections\weights\w\bbox.onnx")

print("Inputs:")
for i in sess.get_inputs():
    print("name:", i.name, "shape:", i.shape)

print("\nOutputs:")
for o in sess.get_outputs():
    print("name:", o.name, "shape:", o.shape)