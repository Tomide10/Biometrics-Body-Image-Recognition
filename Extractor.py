import cv2
import os
import matplotlib.pyplot as plt
import numpy as np


masterFolder = "C:\\Users\\tomid\\Documents\\Biometrics Coursework\\Biometrics\\biometrics"

trainingFolder = masterFolder +"\\training"
testFolder = masterFolder +"\\test"

savedFolder = masterFolder+"\\saved\\"
savedTrainingFolder = savedFolder+"Training\\"
savedTestFolder = savedFolder+"Test\\"

savedTrainingContourFolder = savedTrainingFolder+"Contour\\"
savedTestContourFolder = savedTestFolder+"Contour\\"

images = []
testImages = []
frontImages = []
sideImages = []
stepTrack = 0
imgTrack = ""
contourColour = (0, 0, 255)
features = {}
picCheck = True

testSilhouettes = {}
testContours = {}
trainingSilhouettes = {}
trainingContours = {}

trainTread = None
testTread = None

class BodyImage:    
    def __init__(self, image, subject="", mask = None, grey = None):
        self.image = image
        self.shape = image.shape
        self.subject = subject
        self.invMoments = []
        self.avgX = 0
        self.avgY = 0
        self.moments = {}
        self.cMoments = {}
        self.nMoments = {}
        self.mask = mask
        self.grey = grey

    def new(imagePath, subject, gray = cv2.IMREAD_COLOR):
        if gray == cv2.IMREAD_GRAYSCALE:
            return BodyImage(cv2.imread(imagePath, gray), subject)

        else:
            return BodyImage(cv2.imread(imagePath, gray), subject, cv2.cvtColor(cv2.imread(imagePath, gray), cv2.COLOR_RGB2GRAY))
    
    sobelMaskX = [[1, 2, 1],[0, 0, 0],[-1, -2, -1]]
    sobelMaskY = [[1, 0, -1],[2, 0, -2],[1, 0, -1]]

    meanMask = [[1/9, 1/9, 1/9], [1/9, 1/9, 1/9], [1/9, 1/9, 1/9]]
    oneMask = [[1, 1, 1], [1, 1, 1], [1, 1, 1]]

    scharrMaskX = [[3, 10, 3],[0, 0, 0],[-3, -10, -3]]
    scharrMaskY = [[3, 0, -3],[10, 0, -10],[3, 0, -3]]

    def show(self):
        cv2.namedWindow("Image", cv2.WINDOW_NORMAL)
        cv2.imshow("Image", self.image)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    def histogram(self):
        histVals = {}
        for i in range(256):
            histVals[i] = 0
        
        maxN = 0
        for x in range(self.image.shape[0]):
            for y in range(self.image.shape[1]):
                if int(self.image[x, y]) != 0:
                    maxN = max(maxN, self.image[x, y])
                    histVals[int(self.image[x, y])] += 1
        print(maxN)
        for key in histVals.keys():
            histVals[key] = histVals[key]/(self.image.shape[0]*self.image.shape[1])
        plt.plot(histVals.keys(), histVals.values())
        plt.show()

    def applyFilter(self, filt, x, y, newImage):
        vals = 0
        for j in range(3):
            for i in range(3):
                currentX = x + i - 1
                currentY = y + j - 1
                if not any([currentX < 0, currentX>=self.image.shape[0], currentY<0, currentY>=self.image.shape[1]]):
                    vals += filt[j][i]*int(self.image[currentX, currentY])
        newImage[x, y] = abs(vals)

    def sobel(self):
        sx = cv2.convertScaleAbs(cv2.Sobel(self.image, cv2.CV_16S, 0,1))
        sy = cv2.convertScaleAbs(cv2.Sobel(self.image, cv2.CV_16S, 1,0))
        
        for x in range(self.image.shape[0]):
            for y in range(self.image.shape[1]):
                self.image[x, y] = sx[x, y]*0.5 + sy[x, y]*0.5
                #Do square method instead
    
    def segment(self, threshold):
        for x in range(self.image.shape[0]):
            for y in range(self.image.shape[1]):
                if self.image[x,y] > threshold:
                    self.image[x,y] = 0
                else:
                    self.image[x,y] = 255
               
    def save(self, name):
        return cv2.imwrite(name, self.image)



def chromaKey(image, originalImage):
    hsv = cv2.cvtColor(originalImage, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([63, 125, 73]), np.array([73, 255, 255]))
    
    newImage = cv2.bitwise_and(image, image, mask=cv2.bitwise_not(mask))
    return newImage

def focusCentre(image):
    for x in range(image.shape[0]):
        for y in range(image.shape[1]):
            if (x < 280 or x > 1525 or y < 800 or y > 1740):
                image[x, y] = 0
    return image


def generateTread(type):
    if type == "Training":
        global trainTread
        image = images[0].image
        for img in images[1:]:
            image = cv2.addWeighted(image, 0.9, img.image, 0.1, 0)

        BodyImage(image).save(masterFolder+"\\TreadmillTrain.jpg")
        mask = chromaKey(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), image)[865:, 730:980]

        new = np.zeros((image.shape[0], image.shape[1]), dtype=np.uint8)
        new[865:, 730:980] = mask
    
        _, trainTread = cv2.threshold(new, 1, 255, cv2.THRESH_BINARY_INV)

        M = np.float32([
	        [1, 0, -1],
	        [0, 1, 0]
        ])

        for _ in range(200):
            trainTread = cv2.bitwise_and(cv2.warpAffine(trainTread, M, (trainTread.shape[1], trainTread.shape[0])), trainTread)
    else:
        global testTread
        image = testImages[0].image
        for img in testImages[1:]:
            image = cv2.addWeighted(image, 0.9, img.image, 0.1, 0)

        BodyImage(image).save(masterFolder+"\\TreadmillTest.jpg")
        mask = chromaKey(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), image)[865:, 730:1010]

        new = np.zeros((image.shape[0], image.shape[1]), dtype=np.uint8)
        new[865:, 730:1010] = mask
    
        _, testTread = cv2.threshold(new, 1, 255, cv2.THRESH_BINARY_INV)

        M = np.float32([
	        [1, 0, -1],
	        [0, 1, 0]
        ])

        for _ in range(200):
            testTread = cv2.bitwise_and(cv2.warpAffine(testTread, M, (testTread.shape[1], testTread.shape[0])), testTread)

def removeTread(image, type):
    if type == "Training":
        return cv2.bitwise_and(image, image, mask=trainTread)
    else:
        return cv2.bitwise_and(image, image, mask=testTread)

    

def testSteps(imageA, imageB, type):
    global picCheck
    a = imageA.image.copy()
    b = imageB.image.copy()

    a = removeTread(a, type)
    b = removeTread(b, type)

    orgGreyA =  cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
    orgGreyB =  cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)

    focusA = BodyImage(focusCentre(chromaKey(a, a)))
    focusB = BodyImage(focusCentre(chromaKey(b, b)))

    greyA = cv2.cvtColor(focusA.image, cv2.COLOR_BGR2GRAY)
    greyB = cv2.cvtColor(focusB.image, cv2.COLOR_BGR2GRAY)
    
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))

    maskA = cv2.morphologyEx(greyA, cv2.MORPH_OPEN, kernel)
    maskB = cv2.morphologyEx(greyB, cv2.MORPH_OPEN, kernel)

    dilatedA = cv2.dilate(maskA, cv2.getStructuringElement(cv2.MORPH_RECT,(5,5)), iterations=1)
    dilatedB = cv2.dilate(maskB, cv2.getStructuringElement(cv2.MORPH_RECT,(5,5)), iterations=1)
    
    contourA, _ = cv2.findContours(dilatedA, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    maxA = (0, None)
    for x in contourA:
        if len(x) > maxA[0]:
            maxA = (len(x), x)

    contourB, _ = cv2.findContours(dilatedB, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    maxB = (0, None)
    for x in contourB:
        if len(x) > maxB[0]:
            maxB = (len(x), x)
    
    silhouetteA = BodyImage(cv2.bitwise_and(orgGreyA, orgGreyA, mask=cv2.drawContours(np.zeros((imageA.shape[0], imageA.shape[1], 1), dtype=np.uint8), [maxA[1]], -1, 255,thickness=-1)), imageA.subject)
    silhouetteB = BodyImage(cv2.bitwise_and(orgGreyB, orgGreyB, mask=cv2.drawContours(np.zeros((imageB.shape[0], imageB.shape[1], 1), dtype=np.uint8), [maxB[1]], -1, 255,thickness=-1)), imageB.subject)
    
    picCheck = False
    if type == "Training":
        trainingContours[imageA.subject] = (maxA[1], maxB[1])
        trainingSilhouettes[imageA.subject] = (silhouetteA, silhouetteB)
    else:
        testContours[imageA.subject] = (maxA[1], maxB[1])
        testSilhouettes[imageA.subject] = (silhouetteA, silhouetteB, "")

    return silhouetteA, silhouetteB, maxA[1], maxB[1]

def setTrainData(getFromFile):
    global images
    for i in range(0, len(images), 2):
        if (getFromFile):
            trainingSilhouettes[images[i].subject] = (BodyImage.new(savedTrainingFolder+"\\Front\\"+images[i].subject+".jpg", images[i].subject, cv2.IMREAD_GRAYSCALE),BodyImage.new(savedTrainingFolder+"\\Side\\"+images[i].subject+".jpg", images[i].subject, cv2.IMREAD_GRAYSCALE))
            trainingContours[images[i].subject] =    (np.load(savedTrainingContourFolder+images[i].subject+"F.npy"), np.load(savedTrainingContourFolder+images[i].subject+"S.npy"))
        else:
            imageA, imageB, contA, contB = testSteps(images[i], images[i+1], "Training")
            imageA.save(savedTrainingFolder+"\\Front\\"+imageA.subject+".jpg")
            imageB.save(savedTrainingFolder+"\\Side\\" +imageB.subject+".jpg")
            np.save(savedTrainingContourFolder+imageA.subject+"F.npy", contA)
            np.save(savedTrainingContourFolder+imageA.subject+"S.npy", contB)
            trainingSilhouettes[images[i].subject] = (BodyImage.new(savedTrainingFolder+"\\Front\\"+images[i].subject+".jpg", images[i].subject, cv2.IMREAD_GRAYSCALE),BodyImage.new(savedTrainingFolder+"\\Side\\"+images[i].subject+".jpg", images[i].subject, cv2.IMREAD_GRAYSCALE))
            trainingContours[images[i].subject] = (np.load(savedTrainingContourFolder+images[i].subject+"F.npy"), np.load(savedTrainingContourFolder+images[i].subject+"S.npy"))
            print("Front "+str(i+1)+"/"+str(len(images)))
            print("Side "+str(i+2)+"/"+str(len(images)))
                

        

def setTestData(getFromFile):
    correctSubjects = [
        "021z001",
        "021z001",
        "021z002",
        "021z002",
        "021z003",
        "021z003",
        "021z004",
        "021z004",
        "021z005",
        "021z005",
        "021z006",
        "021z006",
        "021z007",
        "021z007",
        "021z008",
        "021z008",
        "021z009",
        "021z009",
        "021z010",
        "021z010",
        "024z011",
        "024z011"
    ]
    for i in range(0, len(testImages), 2):
        if (getFromFile):
            testSilhouettes[testImages[i+1].subject] = (BodyImage.new(savedTestFolder+"\\Front\\"+testImages[i+1].subject+".jpg", testImages[i+1].subject, cv2.IMREAD_GRAYSCALE),BodyImage.new(savedTestFolder+"\\Side\\"+testImages[i+1].subject+".jpg", testImages[i+1].subject, cv2.IMREAD_GRAYSCALE), correctSubjects[i])
            testContours[testImages[i+1].subject]    = (np.load(savedTestContourFolder+testImages[i+1].subject+"F.npy"), np.load(savedTestContourFolder+testImages[i+1].subject+"S.npy"))
        else:
            imageA, imageB, contA, contB = testSteps(testImages[i+1], testImages[i], "Test")
            testSilhouettes[imageA.subject] = (testSilhouettes[imageA.subject][0],testSilhouettes[imageA.subject][1],correctSubjects[i])
            testContours[imageA.subject] = (contA, contB)

            imageA.save(savedTestFolder+"\\Front\\"+imageA.subject+".jpg")
            imageB.save(savedTestFolder+"\\Side\\" +imageA.subject+".jpg")
            np.save(savedTestContourFolder+imageA.subject+"F.npy", contA)
            np.save(savedTestContourFolder+imageA.subject+"S.npy", contB)
            testSilhouettes[testImages[i+1].subject] = (BodyImage.new(savedTestFolder+"\\Front\\"+testImages[i+1].subject+".jpg", testImages[i+1].subject, cv2.IMREAD_GRAYSCALE),BodyImage.new(savedTestFolder+"\\Side\\"+testImages[i+1].subject+".jpg", testImages[i+1].subject, cv2.IMREAD_GRAYSCALE), correctSubjects[i])
            testContours[testImages[i+1].subject]    = (np.load(savedTestContourFolder+testImages[i+1].subject+"F.npy"), np.load(savedTestContourFolder+testImages[i+1].subject+"S.npy"))
            print("Test "+str(i+1)+"/"+str(len(testImages)))
            print("Test "+str(i+2)+"/"+str(len(testImages)))

 
def prepData():
    trainingPaths = os.listdir(trainingFolder)
    for i in trainingPaths:
        image = BodyImage.new(trainingFolder+"\\"+i, i[:7])
        images.append(image)
    generateTread("Training")

    testPaths = os.listdir(testFolder)
    for i in testPaths:
        image = BodyImage.new(testFolder+"\\"+i, i[:8])
        testImages.append(image)
    generateTread("Test")

    


