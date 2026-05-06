import serial
import serial.tools.list_ports
import joblib
import numpy as np
import time

# -------- Find Arduino Port Automatically --------
ports = list(serial.tools.list_ports.comports())
arduino_port = None

for p in ports:
    if "Arduino" in p.description or "CH340" in p.description:
        arduino_port = p.device
        break

if arduino_port is None:
    raise Exception("Arduino not found. Plug in the board.")

print("Arduino found on", arduino_port)

# -------- Load ML --------
model = joblib.load("milk_multioutput_model.joblib")
le_type = joblib.load("labelencoder_milktype.joblib")
le_quality = joblib.load("labelencoder_quality.joblib")

ser = serial.Serial(arduino_port,9600)
time.sleep(2)

temp_list, ph_list, turb_list = [], [], []

print("Collecting 10 readings...\n")
test=1
while test==1:
    line = ser.readline().decode().strip()

    if "," in line:
        tempC, pH, turbidity = map(float,line.split(","))

        print("Reading",len(temp_list)+1,tempC,pH,turbidity)

        temp_list.append(tempC)
        ph_list.append(pH)
        turb_list.append(turbidity)

        if len(temp_list)==10:
            avg_temp = sum(temp_list)/10
            avg_ph = sum(ph_list)/10
            avg_turb = sum(turb_list)/10

            milk_type_enc = int(le_type.transform(["Cow"])[0])

            features = [0,avg_temp,avg_ph,avg_turb,
                        220,215,210,30,5,85,
                        milk_type_enc]

            X = np.array(features).reshape(1,-1)

            pred = model.predict(X)[0]

            quality = le_quality.inverse_transform(
                [int(np.clip(round(pred[0]),0,len(le_quality.classes_)-1))]
            )[0]

            print("\nFINAL PREDICTION")
            print("Quality:",quality)
            print("Remaining Hours:",pred[1])
            print("-------------------------\n")

            temp_list.clear()
            ph_list.clear()
            turb_list.clear()
            test=int(input())
