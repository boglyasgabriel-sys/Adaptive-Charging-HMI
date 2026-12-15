import numpy as np
import copy
import matplotlib.pyplot as plt

#______________________________________________________________________________________________
#
# Algorithme de génération de plans de charge à usage de démo
#______________________________________________________________________________________________


# structure de données pour les objets véhicules
class Vehicule:
    def __init__(self,Ta,Td,Tfc,SoCi,st):
        # paramètres a priori (données au début) :
        self.Ta = Ta # heure d'arrivée (float, en heures)
        self.Td = Td # heure de départ (float, en heures)
        self.Tfc = Tfc # temps de pleine charge (SoC = 0 -> 1) (float, en heures)
        self.SoCi = SoCi # SoC initial (float, entre 0 et 1)
        self.st = st # station initiale affectée, seulement pour Ta = 0 (int st = -1 sinon)
        # paramètres a posteriori (déterminés par l'algo) :
        # self.st = st # station finalement affectée, conserve l'affectation initiale si existante
        self.Tsc = 0.0 # heure de début de charge (float, en heures)
        self.Tcc = 0.0 # temps de charge complète (SoC = SoCi -> 1) (float, en heures)
        self.Tce = 0.0 # temps de charge effectif (SoC = SoCi -> SoCf) (float, en heures)
        self.SoCf = 0.0 # SoC final théorique, au prorata du temps de charge (float, entre 0 et 1)

# fonction de démo
def main():

    # poids du critère d'optimisation
    optWeights = {
        "Tmax": 1e-12, # poids de la durée totale du processus de charge (à minimiser) -> valeur très faible impérative
        "Cm": 1.0, # poids de SoC moyen (à maximiser) -> interprétable comme un coeff d'efficacité de charge
        "Cs": 1.0, # poids de SoC ecart-type (à minimiser) -> interprétable comme un coeff de fair-share
        }

    # paramètres pour l'initialisation aléatoire
    paramsInit = {
        "Nvh": 16, # nombre de véhicules (int)
        "Nst": 4, # nombre de stations de chargement (int)
        "Ta_max": 12.0, #  heure d'arrivée maximale (float, en heures)
        "Tr_min": 6.0, # heure de stationnement minimale (float, en heures)
        "Tr_max": 8.0, # heure de stationnement maximale (float, en heures)
        "Tc_min": 5.0, # durée de charge minimale (float, en heures)
        "Tc_max": 7.0, # durée de charge maximale (float, en heures)
        "SoCi_min": 0.1, # niveau de charge initial minimal (float)
        "SoCi_max": 0.5, # niveau de charge initial maximal (float)       
        "doInitSt": False, # affectation des stations initiales (pour Ta = 0.0 uniquement) (bool)
        }
            
    # initialisation des objets véhicules
    vehicules,Nst = init(paramsInit)
    
    # génération du planning
    Stc,Svh = computePlan(vehicules,Nst,optWeights)
    
    # affichages
    plots(vehicules,Stc,Svh)  

# fonction d'initialisation aléatoire des objets véhicules
def init(paramsInit):
    
    Nst = paramsInit["Nst"]
    rng = np.random.default_rng()
    Ta = paramsInit["Ta_max"]*rng.random(paramsInit["Nvh"])
    Ta = Ta - np.min(Ta)
    Tfc = paramsInit["Tc_min"] + (paramsInit["Tc_max"] - paramsInit["Tc_min"])*rng.random(paramsInit["Nvh"])
    Tr = paramsInit["Tr_min"] + (paramsInit["Tr_max"] - paramsInit["Tr_min"])*rng.random(paramsInit["Nvh"])
    Td = Ta + Tr
    SoCi = paramsInit["SoCi_min"] + (paramsInit["SoCi_max"] - paramsInit["SoCi_min"])*rng.random(paramsInit["Nvh"])
    # instanciation des objets véhicules
    perm = rng.permutation(Nst)
    s = 0
    vehicules = []
    for vh in range(paramsInit["Nvh"]):
        if paramsInit["doInitSt"] & (Ta[vh] == 0.0) & (s < Nst):
            vehicules.append(Vehicule(Ta[vh],Td[vh],Tfc[vh],SoCi[vh],perm[s]))
            s += 1
        else:
            vehicules.append(Vehicule(Ta[vh],Td[vh],Tfc[vh],SoCi[vh],-1))            
        
    return vehicules,Nst

# fonction de génération du planning
def computePlan(vehicules,Nst,optWeights):
    
    Nvh = len(vehicules)
    
    #______________________________________________________________
    #
    # vérification de la cohérence des conditions initiales
    #______________________________________________________________
    
    st = np.empty(0)
    Ta = np.zeros(Nvh)
    error = False
    for vh in range(Nvh):
        Ta[vh] = vehicules[vh].Ta
        if vehicules[vh].st >= 0:
            st = np.append(st,vehicules[vh].st)
            if Ta[vh] > 0.0:
                error = True
    if (len(st) > Nst) | (len(np.unique(st)) < len(st)):
        error = True
    if error: 
        print("Error : Invalid initial vehicules-stations assignment")
        return [],[],0

    #______________________________________________________________
    #
    # identification des stations pré-affectées
    #______________________________________________________________
    
    noPermut = np.vstack((0,0))
    for vh in range(Nvh):
        if (vehicules[vh].st >= 0):
            noPermut = np.append(noPermut,np.vstack((vh,vehicules[vh].st)),1)
       
    #______________________________________________________________
    #
    # 1ere phase : initialisation par algo glouton
    #______________________________________________________________
    
    # calcul des durées de charge complète
    for vh in range(Nvh):
        vehicules[vh].Tcc = vehicules[vh].Tfc*(1-vehicules[vh].SoCi)
    
    # classement des véhicules par temps d'arrivée croissants
    sortOrder = np.argsort(Ta,kind='mergesort')
    
    # boucle sur les ratio de temps de charges possibles, uniformes pour tous les véhicules
    NrT = 10
    rT = (np.arange(NrT)+1)/NrT # équi-répartition entre 1/NrT et 1
    Q_batch = np.zeros(NrT)
    SeqOpt_batch = []
    for idx_rT in range(NrT): # boucle sur les ratio
        Tcum = np.zeros(Nst) # temps cumulé station par station
        SeqOpt = [] # liste des sequences station par station
        for st in range(Nst):
            SeqOpt.append(np.empty(0)) # initialisation par des séquences vides
        for vh in range(Nvh): # boucle sur les véhicules par ordre de temps d'arrivée croissant
            # test de la condition initiale
            if vehicules[sortOrder[vh]].st >= 0:
                nopt = vehicules[sortOrder[vh]].st
            else:
                # recherche de la station qui aurait l'heure de fin de charge la plus faible
                nopt = np.argmin(np.maximum(vehicules[sortOrder[vh]].Ta,Tcum) + vehicules[sortOrder[vh]].Tcc)
            # concaténation (vehicule,ratio) à la fin de la séquence de la station localement optimale
            if len(SeqOpt[nopt]) == 0:
                SeqOpt[nopt] = np.vstack((sortOrder[vh],rT[idx_rT]))
            else:
                SeqOpt[nopt] = np.append(SeqOpt[nopt],np.vstack((sortOrder[vh],rT[idx_rT])),1)
            # mise à jour du temps cumulé de la station localement optimale
            Tcum[nopt] += min(rT[idx_rT]*vehicules[sortOrder[vh]].Tcc,vehicules[sortOrder[vh]].Td)
        # memorisation des séquences pour ce ratio
        SeqOpt_batch.append(SeqOpt)
        # calcul du critère d'optimisation pour ce ratio, sans mise à jour des vehicules
        Q_batch[idx_rT] = decodSequences(vehicules,optWeights,SeqOpt,False)
        
    # choix du ratio qui minimise le critère
    idx_rT_opt = np.argmin(Q_batch)
    SeqOpt = SeqOpt_batch[idx_rT_opt]
    Qmin = Q_batch[idx_rT_opt]
    
    #______________________________________________________________
    #
    # 2eme phase : optimisation itérative par permutations aléatoires
    #______________________________________________________________   
    
    Nit = 100 # nombre maximum d'itérations
    Npmax = Nst # nombre maximum de permutations enchaînées
    B = 100 # nombre de batches en parallèle dans chaque itération
    s = 0 # compteur d'itérations sans amélioration
    smax = 5; # valeur limite de s pour arrêter l'algo
    rng = np.random.default_rng()
    # boucle sur les itérations
    for it in range(Nit):
        Q_batch = np.zeros(B)
        SeqOpt_batch = []
        # boucle sur les batches 
        for b in range(B):
            SeqOpt_temp = copy.deepcopy(SeqOpt)
            # enchainement des permutations
            for p in range(rng.integers(Npmax)):
                permut(SeqOpt_temp,noPermut)
            # memorisation de la solution permutée avec sa valeur du critère
            Q_batch[b] = decodSequences(vehicules,optWeights,SeqOpt_temp,False)
            SeqOpt_batch.append(SeqOpt_temp)
        # choix du meilleur batch
        bopt = np.argmin(Q_batch)
        # test de l'amélioration du critère
        if Q_batch[bopt] < Qmin:
            Qmin = Q_batch[bopt]
            SeqOpt = SeqOpt_batch[bopt]
            s = 0
        else:
            s += 1
        # test d'arrêt de l'algo
        if s == smax:
            break
        
    #______________________________________________________________
    #
    # 3eme phase : optimisation des ratio de temps de charge véhicule par véhicule
    #______________________________________________________________   
        
    Nit = 100 # nombre maximum d'itérations
    B = 100 # nombre de batches en parallèle dans chaque itération
    s = 0 # compteur d'itérations sans amélioration
    smax = 5; # valeur limite de s pour arrêter l'algo
    # boucle sur les itérations
    for it in range(Nit):
        Q_batch = np.zeros(B)
        SeqOpt_batch = []
        # boucle sur les batches 
        for b in range(B):
            SeqOpt_temp = copy.deepcopy(SeqOpt)
            # boucle sur les stations
            for nst in range(Nst):
                if len(SeqOpt_temp[nst]) > 0:
                    # boucle sur les véhicules affectés à la station
                    for nvh in range(SeqOpt_temp[nst].shape[1]-1):
                        delta = 0.01; # amplitude de varation du ratio de temps de charge
                        rT_new =  max(min(SeqOpt_temp[nst][1,nvh] + delta*rng.random(),1.0),0.0)
                        SeqOpt_temp[nst][1,nvh] = rT_new
            # memorisation de la solution permutée avec sa valeur du critère
            Q_batch[b] = decodSequences(vehicules,optWeights,SeqOpt_temp,False)
            SeqOpt_batch.append(SeqOpt_temp)
        # choix du meilleur batch
        bopt = np.argmin(Q_batch)
        # test de l'amélioration du critère
        if Q_batch[bopt] < Qmin:
            Qmin = Q_batch[bopt]
            SeqOpt = SeqOpt_batch[bopt]
            s = 0
        else:
            s += 1
        # test d'arrêt de l'algo
        if s == smax:
            break
    
    # decodage des séquences, avec mise à jour des vehicules
    Stc,Svh = decodSequences(vehicules,optWeights,SeqOpt,True)

    #______________________________________________________________
    #
    # 4eme phase : remplissage des trous dans le planning
    #______________________________________________________________

    # boucle sur les stations
    for nst in range(Nst):
        if len(SeqOpt[nst]) > 0:
            if SeqOpt[nst].shape[1] > 1:
                # cas des trous entre deux charges
                for nvh in range(SeqOpt[nst].shape[1]-1):
                    nvh1 = np.int32(SeqOpt[nst][0,nvh])
                    nvh2 = np.int32(SeqOpt[nst][0,nvh+1])
                    rT_new = (vehicules[nvh2].Tsc - vehicules[nvh1].Tsc)/vehicules[nvh1].Tcc
                    SeqOpt[nst][1,nvh] = min(rT_new,1.0);
            if SeqOpt[nst].shape[1] > 0:
                # cas des trous en fin de séquence
                nvh = np.int32(SeqOpt[nst][0,-1])
                rT_new = vehicules[nvh].Td/vehicules[nvh].Tcc;
                SeqOpt[nst][1,-1] = min(rT_new,1.0);

    # decodage final des séquences, avec mise à jour des vehicules
    Stc,Svh = decodSequences(vehicules,optWeights,SeqOpt,True)
    
    return Stc,Svh

# fonction de permutation aléatoire
def permut(SeqOpt,noPermut):

    Nst = len(SeqOpt)
    rng = np.random.default_rng()
    
    # choix de la source
    sts = rng.integers(Nst)
    if len(SeqOpt[sts]) > 0:
        if SeqOpt[sts].shape[1] > 0:
            idxs = rng.integers(SeqOpt[sts].shape[1])
            vhs = SeqOpt[sts][0,idxs]
            if (np.any(np.int32(vhs) == noPermut[0,:]) & np.any(sts == noPermut[1,:])):
                return
        else:
            return
    else:
        return
    
    # choix de la destination
    std = rng.integers(Nst)
    if len(SeqOpt[std]) > 0:
        if SeqOpt[std].shape[1] > 0:
            idxd = rng.integers(SeqOpt[std].shape[1])
            vhd = SeqOpt[sts][0,0]
            if (np.any(np.int32(vhd) == noPermut[0,:]) & (idxd == 1)):
                return
        else:
            idxd = 0
    else:
        idxd = 0
    
    # realisation de la permutation
    vh_move = SeqOpt[sts][0,idxs]
    rT_move = SeqOpt[sts][1,idxs]
    SeqOpt[sts] = np.delete(SeqOpt[sts],idxs,1)
    if len(SeqOpt[std]) > 0:
        SeqOpt[std] = np.insert(SeqOpt[std],idxd,np.array([vh_move,rT_move]),1)
    else:
        SeqOpt[std] = np.vstack((vh_move,rT_move))
        
# fonction de calcul du critère d'optimisation et de mise à jour des objets véhicules
def decodSequences(vehicules,optWeights,SeqOpt,doUpdateVh):

    Nvh = len(vehicules)
    Nst = len(SeqOpt)
    Tcum = np.zeros(Nst)
    Ta = np.zeros(Nvh)
    SoCf = np.zeros(Nvh)
    Tsc = np.zeros(Nvh)
    Tce = np.zeros(Nvh)
    St = np.int32(-1*np.ones(Nvh))
    
    # initialisation des séquences, en mode mise à jour des véhicules uniquement
    if doUpdateVh:
        Stc = []
        Svh = []
        for st in range(Nst):
            Stc.append(np.empty(0))
            Svh.append(np.int32(np.empty(0)))
    
    # boucle sur les stations
    for st in range(Nst):
        if len(SeqOpt[st]) > 0:
            # boucle sur les véhicules affectés à la station
            for idx in range(SeqOpt[st].shape[1]):
                vh = np.int32(SeqOpt[st][0,idx]) # indice de véhicule courant
                rT = SeqOpt[st][1,idx] # ratio de temps de charge courant
                Ta[vh] = vehicules[vh].Ta
                St[vh] = st # affectation du véhicule à la station
                if Ta[vh] > Tcum[st]:
                    # si le véhicule n'est pas encore là, on insère une attente
                    if doUpdateVh:
                        # construction des séquences, en mode mise à jour des véhicules uniquement
                        if len(Stc) == 0:
                            Stc[st] = Ta[vh]-Tcum[st]
                            Svh[st] = -1
                        else:
                            Stc[st] = np.append(Stc[st],Ta[vh]-Tcum[st])
                            Svh[st] = np.append(Svh[st],-1)
                    Tcum[st] = Ta[vh]
                # on fixe l'heure de début de charge
                Tsc[vh] = Tcum[st]
                # calcul du temps de charge effectif pour ce véhicule
                Tce[vh] = min(rT*vehicules[vh].Tcc,vehicules[vh].Td - Tsc[vh])       
                if doUpdateVh:
                    # construction des séquences, en mode mise à jour des véhicules uniquement
                    if len(Stc) == 0:
                        Stc[st] = Tce[vh]
                        Svh[st] = vh     
                    else:
                        Stc[st] = np.append(Stc[st],Tce[vh])
                        Svh[st] = np.append(Svh[st],vh)
                # mise à jour du temps cumulé de la station courante
                Tcum[st] += Tce[vh]
                # calcul du niveau de charge final pour le véhicule courant
                SoCf[vh] = Tce[vh]/vehicules[vh].Tfc + vehicules[vh].SoCi  
           
    # vérification du respect des conditions initiales
    errorInit = False
    for vh in range(Nvh):
        if (vehicules[vh].st >= 0) & (St[vh] != vehicules[vh].st):
            errorInit = True
    
    if doUpdateVh:
        # mise à jour des info véhicules
        print("mean SoC = " + np.array2string(np.mean(SoCf)))
        for vh in range(Nvh):
            vehicules[vh].Tce = Tce[vh]
            vehicules[vh].Tsc = Tsc[vh]
            vehicules[vh].st = St[vh]
            vehicules[vh].SoCf = SoCf[vh]
        return Stc,Svh
    else:
        # calcul du critère d'optimisation
        bigM = 1e6
        Q = optWeights["Tmax"]*np.max(Tcum) + optWeights["Cm"]*np.mean(1-SoCf) + optWeights["Cs"]*np.std(SoCf,ddof=1)
        # pénalisation des solutions où la charge ne démarre pas sur une station
        if (np.min(Tsc) > 0) | (np.min(St) == -1):
            Q = Q + bigM
        # pénalisation du non-respect des conditions initiales
        if errorInit:
            Q = Q + bigM
        return Q

# fonction d'affichage
def plots(vehicules,Stc,Svh):

    Nvh = len(vehicules)
    Nst = len(Stc)    

    # couleurs et lablels
    vhColors = plt.colormaps['turbo'](np.linspace(0.2,0.8,Nvh))
    vhColors = np.vstack((np.array([1.0,1.0,1.0,1.0]),vhColors))
    vhLabels = ['']
    Tdmax = 0
    for nvh in range(Nvh):
        vhLabels.append('vh'+str(nvh))
        Tdmax = max(vehicules[nvh].Td,Tdmax)
    
    # affichage du planning par bornes
    fig, (ax1,ax2,ax3) = plt.subplots(3,1,figsize=(10,17))
    ax1.invert_yaxis()
    for nst in range(Nst):
        if len(Stc[nst]) > 0:
            width = Stc[nst]
            lefts = np.cumsum(Stc[nst]) - Stc[nst]
            idxs = Svh[nst]+1
            colors = vhColors[idxs,:]
            labels = [vhLabels[idx] for idx in idxs]
            rects1 = ax1.barh('st'+str(nst),width,left=lefts,color=colors)
            ax1.bar_label(rects1,labels=labels,label_type='center',color=[0.2,0.2,0.2,1])
    ax1.set_xlim(0,Tdmax)
    ax1.set_xlabel('time (h)')
    ax1.set_title('Schedule by station')
    
    # affichage du planning par véhicules
    ax2.invert_yaxis()
    for nvh in range(Nvh):
        width = [vehicules[nvh].Tce,vehicules[nvh].Tcc-vehicules[nvh].Tce]
        left = [vehicules[nvh].Tsc,vehicules[nvh].Tsc+vehicules[nvh].Tce]
        colors = [vhColors[nvh+1,:],[0.8,0.8,0.8,1]]
        labels = ['st'+str(vehicules[nvh].st),'']     
        if vehicules[nvh].Ta < vehicules[nvh].Tsc:
            x = [vehicules[nvh].Ta,vehicules[nvh].Tsc]
            y = [nvh,nvh]
            ax2.plot(x,y,',-k')
        ax2.plot(vehicules[nvh].Ta,nvh,'d-m',markersize=8)            
        if (vehicules[nvh].Tsc+vehicules[nvh].Tcc) < vehicules[nvh].Td:
            x = [(vehicules[nvh].Tsc+vehicules[nvh].Tcc),vehicules[nvh].Td]
            y = [nvh,nvh]
            ax2.plot(x,y,',-k')
        ax2.plot(vehicules[nvh].Td,nvh,'d-m',markersize=8)     
        rects2 = ax2.barh('vh'+str(nvh),width,left=left,color=colors)
        ax2.bar_label(rects2,labels=labels,label_type='center',color=[0.2,0.2,0.2,1])
    ax2.set_xlim(0,Tdmax)
    ax2.set_xlabel('time (h)')
    ax2.set_title('Schedule by vehicule')

    # affichage des états de charge
    ax3.invert_yaxis()
    for nvh in range(Nvh):
        widths = [vehicules[nvh].SoCi,vehicules[nvh].SoCf-vehicules[nvh].SoCi]
        lefts = [0,vehicules[nvh].SoCi]
        colors = [[0.8,0.8,0.8,1],vhColors[nvh+1,:]]
        ax3.barh('vh'+str(nvh),widths,left=lefts,color=colors)
    ax3.set_xlabel('Sate of charge')
    ax3.set_title('State of charge evolution')
    plt.show()

if __name__ == "__main__":
    main()