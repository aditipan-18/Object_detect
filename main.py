import cv2         #DNN
thres=0.5    #Threshold to detect object
cap=cv2.VideoCapture(0) 
cap.set(3,648)   #setting width of video frame
cap.set(4,448)   #set the height of video frame
cap.set(10,70)   #set the brightness
className=[]     #empty list
classFile='coco.names'    # filename of class
with open(classFile,'rt') as f:
    className=f.read().rstrip('\n').split('\n')
configPath='ssd_mobilenet_v3_large_coco_2020_01_14.pbtxt'    # input feature
weightsPath='frozen_inference_graph.pb'
net=cv2.dnn_DetectionModel(weightsPath,configPath)      #built-in model to create 
net.setInputSize(320,320)
net.setInputScale(1.0/127.5)
net.setInputMean((127.5,127.5,127.5))
net.setInputSwapRB(True)
#start cammera
while True:
    success,img=cap.read()
    classIds,confs,bbox=net.detect(img,confThreshold=thres)
    print(classIds,bbox)
    if len(classIds)!=0:
        for classId ,confidence,box in zip(classIds,confs.flatten(), bbox):
            cv2.rectangle(img,box,color=(0,255,0),thickness=2)
            cv2.putText(img,className[classId-1].upper() , (box[1]+0,box[1]+30) , cv2.FONT_HERSHEY_COMPLEX, 1,(0,255,0),2)
    cv2.imshow("Output",img)
    if cv2.waitKey(1) &  0xFF==ord('q'):
        break