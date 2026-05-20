
import Classifier as cls
import Extractor as ext
import matplotlib.pyplot as plt
import numpy as np

found = []
first = True
CCRs = {}
CCRs[-1] = 0
def variationHistograms():
    pass

def CCR(rank):
    if rank < 0:
        return 0
    total = 0
    for (n, ranks, correctSubject) in cls.testClasses:
        if n not in found:
            if ranks[rank][0][:7] == correctSubject:
                found.append(n)
                total += 1
    total /= len(cls.testClasses)
    total += CCRs[rank-1]
    CCRs[rank] = total
    return total 



def plotInter():
    dists = []
    corrects = []
    for subject in cls.testFeatures.keys():
        corrects.append(ext.testSilhouettes[subject][2])

    for subject in cls.testFeatures.keys():
        for key in cls.trainingFeatures.keys():
            if key != ext.testSilhouettes[subject][2]:
                dists.append(np.sum(np.abs(np.array(cls.trainingFeatures[key])**2 - np.array(cls.testFeatures[subject])**2)**0.5))
    return dists

def plotIntra():
    dists = []
    for subject in cls.testFeatures.keys():
        cs = ext.testSilhouettes[subject][2]
        dists.append(np.sum(np.abs(np.array(cls.trainingFeatures[cs])**2 - np.array(cls.testFeatures[subject])**2)**0.5))
    return dists

def intraInterVar(intras, inters, bins = 10):
    plt.cla()
    
    plt.xlabel("Euclidean Distance (Scaled)")
    plt.ylabel("Probability Density")
    plt.title("Intra/Inter Class Variation")

    maxA = max(inters)
    intras = list(map(lambda x : (x/maxA), intras))
    inters = list(map(lambda x : (x/maxA), inters))

    countsA, binsA = np.histogram(intras, bins, range=(min(intras), max(inters)))
    countsB, binsB = np.histogram(inters, bins, range=(min(intras), max(inters)))
    
    plt.hist(binsA[:-1], binsA, alpha = 0.5, weights = countsA/(sum(countsA)))
    plt.hist(binsB[:-1], binsB, alpha = 0.5, weights = countsB/(sum(countsB)))
    plt.legend(["Intra-Class", "Inter-Class"])
    plt.savefig("Intra-Inter Class.jpg")
    plt.show()



def ROC(intras, inters, label):
    global first
    FAR = []
    FRR = []

    dists = np.concatenate([intras, inters])
    thresholds = np.linspace(min(dists), max(dists), 1000)
    for t in thresholds:
        FRR.append(np.sum(intras > t)/len(intras))
        FAR.append(np.sum(inters <= t)/len(inters))
    
    TPR = 1 - np.array(FRR)
   
    plt.cla()
    plt.ylim(-0.03, 1.03)
    plt.xlim(-0.03, 1.03)
    plt.xlabel("False Accept Rate (FAR)")
    plt.ylabel("True Positive Rate (TPR)")
    plt.title("ROC Curves")
    plt.grid()
        
    plt.plot(FAR, TPR, label = label)
    plt.show()
    

    FAR = np.array(FAR)
    FRR = np.array(FRR)
    index = np.argmin(np.abs(FAR - FRR))
    EER = round(((FAR[index] + FRR[index]) / 2)*100, 2)

  
    TP = np.sum(intras <= thresholds[index])
    TN = np.sum(inters > thresholds[index])
    FN = np.sum(intras > thresholds[index])
    FP = np.sum(inters <= thresholds[index])
    CCRatEER = round(100*(TP+TN)/(TP+TN+FP+FN), 2)

    print(label)
    print("Equal Error Rate: "+str(EER)+"%")
    print("CCR at EER: " + str(CCRatEER)+"%")
    


def CMC(labeled):
    global CCRs
    global found
    global first

    CCRs = {}
    CCRs[-1] = 0
    

    found = []
    idRate = []
    idRate.append(0)
    for i in range(0, len(cls.testClasses[0][1])):
        idRate.append(CCR(i))
    rank = list(range(0,(len(cls.testClasses[0][1])+1)))
    for i in range(len(cls.testClasses)):
        print(cls.testClasses[i][1][:5], cls.testClasses[i][2])
    if first:
        #first = False
        ax = plt.axes()
        plt.cla()
        plt.xlabel("Rank")
        plt.ylabel("Accuracy")
        plt.title("CMC Curves")
        ax.grid(True, "both")
        ax.xaxis.set_minor_locator(plt.MultipleLocator(1))
        ax.set_xlim(0, 30)
        ax.set_ylim(-0.05, 1.05)
        ax.yaxis.set_major_locator(plt.MultipleLocator(1/len(cls.testClasses)))
        
        oneLine = plt.axvline(x=1)
        oneLine.set_color("black")
        oneLine.set_linestyle("--")
        print(rank[1:])
        plt.plot(rank[1:], idRate[1:], label=labeled)
        #plt.savefig("CMC Curve, " + profileType[1] + ", " +  ", " + str(datetime.datetime.now()).replace(":", "")+".jpg")
        print("Rank 1 Accuracy: "+str(round(CCRs[0]*100, 2)) + "%")
        plt.show()

    else:
        plt.plot(rank[1:], idRate[1:], label=labeled)    
        #plt.savefig("CMC Curve, " + profileType[1] + ", " +  ", " + str(datetime.datetime.now()).replace(":", "")+".jpg")
        print("Rank 1 Accuracy: "+str(round(CCRs[0]*100, 2)) + "%")



methods = ["Combination", "Horizontal Projection", "Local Binary Pattens", "Subject Height"]
profileType = (cls.BOTH, "Both")

getFromfiles = False 
featureType = 0
cls.run(featureType, profileType[0], getFromfiles)
inters = plotInter()
intras = plotIntra()
CMC(methods[featureType])
ROC(intras, inters, methods[featureType])
intraInterVar(intras, inters, 20)

