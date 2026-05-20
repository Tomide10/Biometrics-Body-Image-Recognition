import Extractor as ext
import cv2
import numpy as np


testClasses = []
classes = []

n = 0
first = True

projWeight = 8000
LBPWeight = 1
heightWeight = 450
HOGWeight = 0
RSDWeight = 1
InvWeight = 1

widthWeight, ratioWeight = 0, 0

trainingFeatures = {}
testFeatures = {}

FRONT = 0, 1
SIDE = 1, 2
BOTH = 0, 2

profileType = 0

def generateFeatures(featType):
    for subject in ext.trainingSilhouettes.keys():
        trainingFeatures[subject] = []

    for subject in ext.testSilhouettes.keys():
        testFeatures[subject] = []

    
    match(featType):
        case 0:
            projectionFeatures()
            LBPFeatures()       
            sizeFeatures()      
        case 1:
            projectionFeatures()
        case 2:
            LBPFeatures()       
        case 3:
            sizeFeatures()         
        case 4:
            HOGFeatures()  
        case 5:
            RSDFeatures()
        case 6:
            MomentFeatures()
    
    #projectionFeatures()   #Works relatively Well
    #LBPFeatures()          #Works relatively Well
    #sizeFeatures()         #Height works very well, rest not great
    #HOGFeatures()          #Not great, but might improve with finetuning
    

       
def tryHOG(subject, pose, type):
    if type == "Train":
        sil = ext.trainingSilhouettes[subject][pose]
    else:
        sil = ext.testSilhouettes[subject][pose]

    x,y,w,h = cv2.boundingRect(sil.image)
    img = sil.image[y:y+h, x:x+w]
    resized = cv2.resize(img, (64, 128))
    binary = (resized > 0).astype("uint8") * 255
    hog = cv2.HOGDescriptor((64, 128), (8, 8), (8, 8), (2, 2), 9)
    f = hog.compute(binary)
    return list(f)

def tryProj(subject, pose, type):
    if type == "Train":
        sil = ext.trainingSilhouettes[subject][pose]
    else:
        sil = ext.testSilhouettes[subject][pose]

    x,y,w,h = cv2.boundingRect(sil.image)
    img = sil.image[y:y+h, x:x+w]
    resized = cv2.resize(img, (64, 128))
    binary = (resized > 0).astype("uint8") * 255
    proj = np.sum(binary, axis=1)

    projection = proj / np.max(proj)

    projection = cv2.resize(projection.reshape(-1,1), (1, 64)).flatten()
    return projection
    
def tryRSD(subject, pose, type):
    if type == "Train":
        sil = ext.trainingSilhouettes[subject][pose]
        conts = ext.trainingContours[subject][pose].reshape(-1, 2)
    else:
        sil = ext.testSilhouettes[subject][pose]
        conts = ext.testContours[subject][pose].reshape(-1, 2)
    
    bin = np.column_stack(np.where(sil.image > 0))
    cx, cy = np.mean(bin, axis=0)

    numBins = 100

    radial = np.zeros(numBins)
    

    for (x, y) in conts:
        dx = x - cx
        dy = y - cy

        angle = (np.arctan2(dy, dx) + 2*np.pi) % (2*np.pi)
        distance = np.sqrt(dx**2 + dy**2)
        
        binId = int(angle/(2*np.pi) * numBins)

        radial[binId] = max(radial[binId], distance)

    return radial

def tryInv(subject, pose, type):
    if type == "Train":
        sil = ext.trainingSilhouettes[subject][pose]
    else:
        sil = ext.testSilhouettes[subject][pose]
    moments = map(logTransform, cv2.HuMoments(cv2.moments(sil.image)).flatten())
    return moments

def logTransform(moment):
    return -1 * np.copysign(1.0, moment) * np.log10(abs(moment))
def tryLBP(subject, pose, type):
    
    if type == "Train":
        sil = ext.trainingSilhouettes[subject][pose]
    else:
        sil = ext.testSilhouettes[subject][pose]
    x,y,w,h = cv2.boundingRect(sil.image)
    img = sil.image[y:y+h, x:x+w]
    resized = cv2.resize(img, (64, 128))  

    ctr = resized[1:-1, 1:-1]

    lbp = np.zeros_like(ctr, dtype=np.int64)

    lbp |= (resized[:-2, :-2] >= ctr) << 7
    lbp |= (resized[:-2, 1:-1] >= ctr) << 6
    lbp |= (resized[:-2, 2:] >= ctr) << 5
    lbp |= (resized[1:-1, 2:] >= ctr) << 4  
    lbp |= (resized[2:, 2:] >= ctr) << 3 
    lbp |= (resized[2:, 1:-1] >= ctr) << 2 
    lbp |= (resized[2:, :-2] >= ctr) << 1  
    lbp |= (resized[1:-1, :-2] >= ctr) << 0 
   
    return list(lbp.reshape(-1))
            


def findHeight(sil):
    _, _, _, h = cv2.boundingRect(sil.image)
    return h



def projectionFeatures():
    for subject in ext.trainingSilhouettes.keys():
        for pose in range(profileType[0], profileType[1]):
            trainingFeatures[subject].extend(map(lambda x: x*projWeight, tryProj(subject, pose, "Train")))

    for subject in ext.testSilhouettes.keys():
        for pose in range(profileType[0], profileType[1]):
            testFeatures[subject].extend(map(lambda x: x*projWeight, tryProj(subject, pose, "Test")))

def sizeFeatures():
    for subject in ext.trainingSilhouettes.keys():
        for pose in range(profileType[0], profileType[1]):
            sil = ext.trainingSilhouettes[subject][pose]
            trainingFeatures[subject].extend([findHeight(sil)*heightWeight])
    
    for subject in ext.testSilhouettes.keys():
        for pose in range(profileType[0], profileType[1]):
            sil = ext.testSilhouettes[subject][pose]
            testFeatures[subject].extend([findHeight(sil)*heightWeight])

def HOGFeatures():
    for subject in ext.trainingSilhouettes.keys():
        for pose in range(profileType[0], profileType[1]):
            trainingFeatures[subject].extend(map(lambda x: x*HOGWeight, tryHOG(subject, pose, "Train")))

    for subject in ext.testSilhouettes.keys():
        for pose in range(profileType[0], profileType[1]):
            testFeatures[subject].extend(map(lambda x: x*HOGWeight, tryHOG(subject, pose, "Test")))
def LBPFeatures():       
    for subject in ext.trainingSilhouettes.keys():
        for pose in range(profileType[0], profileType[1]):
            trainingFeatures[subject].extend(map(lambda x: x*LBPWeight, tryLBP(subject, pose, "Train")))
    
    for subject in ext.testSilhouettes.keys():
        for pose in range(profileType[0], profileType[1]):
            testFeatures[subject].extend(map(lambda x: x*LBPWeight, tryLBP(subject, pose, "Test")))

def RSDFeatures():
    for subject in ext.trainingSilhouettes.keys():
        for pose in range(profileType[0], profileType[1]):
            trainingFeatures[subject].extend(map(lambda x: x*RSDWeight, tryRSD(subject, pose, "Train")))
    
    for subject in ext.testSilhouettes.keys():
        for pose in range(profileType[0], profileType[1]):
            testFeatures[subject].extend(map(lambda x: x*RSDWeight, tryRSD(subject, pose, "Test")))

def MomentFeatures():
    for subject in ext.trainingSilhouettes.keys():
        for pose in range(profileType[0], profileType[1]):
            trainingFeatures[subject].extend(map(lambda x: x*InvWeight, tryInv(subject, pose, "Train")))
    
    for subject in ext.testSilhouettes.keys():
        for pose in range(profileType[0], profileType[1]):
            testFeatures[subject].extend(map(lambda x: x*InvWeight, tryInv(subject, pose, "Test")))

def getSecond(tuple):
    return tuple[1]

def compare(subject, type):
    dists = []
    for train in trainingFeatures.keys():
        tr = np.array(trainingFeatures[train])
        te = np.array(testFeatures[subject])
        dists.append((train, np.sum(np.abs(tr**2 - te**2)**0.5)))
    return sorted(dists, key=getSecond)


def distance(a, b):
    global n
    if a == 0 and b == 0: return 0
    a = float(a)
    b = float(b)
    eucl = abs(a**2-b**2)**0.5
    chi = 0.5 * np.sum(((a - b) ** 2) / (a + b + 1e-10))
    absDist = abs(a**2-b**2)
    dist2 = (a-b)**2
    #dist3 = abs((1/a) - (1/b))
    return eucl
    

def classify(type = ""):
    global testClasses
    for subject in testFeatures.keys():
        testFeatures[subject].reverse
        list = compare(subject, type)
        print(list)
        testClasses.append((subject, list, ext.testSilhouettes[subject][2]))


def run(type, profType = BOTH, fromFile = True):
    global testClasses
    global first
    global profileType
    profileType = profType
    testClasses = []
    if first:
        first = False
        print("Retrieving Subject Body Images")
        ext.prepData()
        ext.setTrainData(fromFile)
        ext.setTestData(fromFile)
        print("Subject Images Retrieved")
    generateFeatures(type)
    classify("")