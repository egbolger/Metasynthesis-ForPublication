import argparse
import pandas as pd 
import numpy as np
import umap
import hdbscan
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib import colors as mcolors
import seaborn as sns
from sentence_transformers import SentenceTransformer, SimilarityFunction
sbert_model = SentenceTransformer('all-mpnet-base-v2')
from sklearn.feature_extraction.text import CountVectorizer,TfidfVectorizer
from collections import Counter
import contractions # https://github.com/kootenpv/contractions
import yake
import spacy as sC
nlp = sC.load('en_core_web_lg') # trained pipeline for how to handle english data- https://spacy.io/models/en, need lg for WE
plt.rc('text', usetex=True)

# The functions in this file are nearly identical to "CGT_Step1_2.py", we just only kept the necessary functions and cleaned them up a bit


######## UMAP ########

def run_UMAP(data, embedcol, num_dim, umap_params=[15,0.1]): 
    print("Running UMAP")
    # transform embedding column (each value a list) to matrix of values
         # dim (num of entries x dim of embedding (768))
    embedded_vec = pd.DataFrame(data=[data.loc[i,embedcol] for i in range(len(data))], index=None, columns=None)
    print(embedded_vec.head())

    # UMAP Parameters - default in function are default in function
    n_neighbors, min_dist = umap_params[0], umap_params[1] # size of the local neighborhood, how tightly UMAP is allowed to pack points together
    
    if num_dim == 2:
        # Run UMAP and reduce to 2 dimensions
        reducer = umap.UMAP(random_state=3317, n_components=num_dim, n_neighbors = n_neighbors, min_dist = min_dist)
        dimred_data = reducer.fit_transform(embedded_vec)
        print(dimred_data.shape) # puts in 2D space
        print(dimred_data[0:5,])

        # Add dimension reduced data as column in original dataset
        data["x"] = dimred_data.T[0]
        data["y"] = dimred_data.T[1]
    if num_dim == 3:
        # Run UMAP and reduce to 3 dimensions
        reducer = umap.UMAP(random_state=3317, n_components=num_dim, n_neighbors = n_neighbors, min_dist = min_dist)
        dimred_data = reducer.fit_transform(embedded_vec)
        print(dimred_data.shape) # puts in 2D space
        print(dimred_data[0:5,])

        # Add dimension reduced data as column in original dataset
        data["x"] = dimred_data.T[0]
        data["y"] = dimred_data.T[1]
        data["z"] = dimred_data.T[2]

    return data

def just_plot_absdata(data, dim1, dim2, savepath, umap_params=[15,0.1], title_add = ""):
      # Abstract embedded data (no replicates)
    plt.scatter(data[dim1], data[dim2], color="black")
    plt.xlabel("Dimension 1")
    plt.ylabel("Dimension 2")
    params_text = "n_neighbors = " + str(umap_params[0]) + "\n" + "min_dist = " + str(umap_params[1])
    box = {'facecolor': 'none', 'edgecolor': 'black','boxstyle': 'round'}
    xmin, xmax, ymin, ymax = plt.axis()
    plt.text(xmax-1, ymax+1, params_text, bbox=box)
    plt.title("Vectorized Abstract Data Reduced to Two Dimensions" + "\n"+ title_add)
    # plt.savefig("Abstract_Modeling/CGT/figs/abstracts_embedded.png", bbox_inches='tight')
    plt.savefig(savepath[0] + "abstracts_embedded" + dim1 + dim2 + "_" + str(umap_params[0]) + "_" + str(umap_params[1]) + savepath[1] +".png", bbox_inches='tight')
    plt.close()

######## HDBCSAN ########

def run_HDBSCAN(data, hdbscan_params = [5, 5]):
    print("Running HDSCAN")
    # Reshape data from columsn in data set to 2D numpy array 
        # This is the same as dimred_data in `run_UMAP`, but it felt easier to just reshape here than track as return value throughout
    dimred_data = data[['x','y']].to_numpy()

    # Parameters
    min_cluster_size = hdbscan_params[0]
    min_samples = hdbscan_params[1]

    # Run HDBSCAN
    clusterer = hdbscan.HDBSCAN(min_cluster_size=min_cluster_size, min_samples=min_samples, gen_min_span_tree=True)
    clusterer.fit(dimred_data)

    # Add cluster labels and probabilites to dataframe
    data["labels"] = clusterer.labels_
    data["probs"] = clusterer.probabilities_
    # print( data[data["labels"]==7])

    # Relative Validity
    rv = clusterer.relative_validity_

    return data, rv 

def run_soft_HDBSCAN(data, soft_hdbscan_params = [5, 5]):
    print("Running soft HDSCAN")
    # Reshape data from columsn in data set to 2D numpy array 
        # This is the same as dimred_data in `run_UMAP`, but it felt easier to just reshape here than track as return value throughout
    dimred_data = data[['x','y']].to_numpy()

    # Parameters
    min_cluster_size = soft_hdbscan_params[0]
    min_samples = soft_hdbscan_params[1]

    # Run soft HDBSCAN
    clusterer = hdbscan.HDBSCAN(min_cluster_size=min_cluster_size, min_samples=min_samples, gen_min_span_tree=True, prediction_data=True)
    clusterer.fit(dimred_data)
    soft_clusters = hdbscan.all_points_membership_vectors(clusterer)

    # Find max probability for plotting
    max_list = []
    for point in range(len(soft_clusters)):
        max_list.append(max(soft_clusters[point]))

    data["labels"] = clusterer.labels_
    data["max"] = max_list
    return data

######### CLUSTER INFO #############
def get_cluster_df(df, cluster_number):
    return df[df["labels"] == cluster_number].reset_index()

def calc_centroids(sorted_data, num_clust, embed_col):
    centriod_labs_dimred = {} # centroid for dim reduced data
    centriod_labs_fullembeds = {} # centroids for full embeddings

    for clust in num_clust: # for each cluster
        cent_data = get_cluster_df(sorted_data, clust) # get the cluster specific data
        centriod_labs_dimred[clust] = (np.mean(cent_data["x"]), np.mean(cent_data["y"]))
        centriod_labs_fullembeds[clust] = np.mean(cent_data[embed_col])
    
    return(centriod_labs_dimred, centriod_labs_fullembeds)
  

def get_mostrepresent_abst(sorted_data, centriod_dict, num_clust): # gets most representative abstract in each cluster, ie shortest euclidean distance between the centroid of cluster and each point in cluster
    sorted_data["most_rep"] = 0 # add new column in dataframe
    print("IN MOST REP")

    for clust in num_clust:
        cent_data = get_cluster_df(sorted_data, clust) # get data per cluster
        centroid_dimred = centriod_dict[clust] # get centroid for cluster the dim reduced one
        print("The centroid for Cluster", clust,"is: ", centroid_dimred)
        
        # Calculate dictionary of original point index and distances to centroid
        dist_to_centr = {}
        for idx in range(len(cent_data)): # for other points in cluster
             # calc Euclid distance bewteen centroid of cluster and all other points in cluster
            tempx = centroid_dimred[0]-cent_data.loc[idx, "x"]
            tempy = centroid_dimred[1]-cent_data.loc[idx, "y"]
            dist_to_centr[idx] = np.sqrt(tempx**2 + tempy**2) 

        # Get minimum distance
        minval = min(dist_to_centr.values())
        # Find associated key
        minval_idx = [key for key, val in dist_to_centr.items() if val==minval]
        og_idx = cent_data.loc[minval_idx, "index"]

        sorted_data.loc[og_idx, "most_rep"] = 1
    print("Number of Representative is Same as Number of Clusters:", sum(sorted_data["most_rep"]) == len(num_clust))
    return sorted_data


# def get_top3_probability(sorted_data, num_clust, savepath, hdbscanparams = [5, 5], umap_params=[15,0.1]): # get the papers with the top 3 probabilities in the cluster
#     print("Getting top 3")
#     pd.set_option('display.max_columns', None)
#     # Save Path 
#     total_savepath = savepath + "abstract_combinedtop3_" + str(umap_params[0]) + "_" + str(umap_params[1]) + "_" +str(hdbscanparams[0]) + "_" + str(hdbscanparams[1])

#     # Get Cluster Data
#     combined_top3_cols = list(sorted_data.columns)
#     combined_top3 = pd.DataFrame(columns = combined_top3_cols)

#     for clust in num_clust:
#         clust_df = get_cluster_df(sorted_data, clust) # get data per cluster
#         # for clust_df, sort by highest probability 
#         clust_df_sort = clust_df.sort_values(by=['probs'], ascending = False)

#         # extract top 3
#             # note there can be more than 3 with prob = 1 (and the ordering is arbitrary, I am just picking 3)
#         clust_df_top3 = clust_df_sort.iloc[0:3, :]

#         # Combine back to one dataframe 
#         combined_top3 = pd.concat([combined_top3, clust_df_top3])
#     # Sort by label
#     combined_top3_sortedbylabel = combined_top3.sort_values(by=["labels"])
#     combined_top3_sortedbylabel.to_csv(total_savepath + ".csv")
#     print(len(combined_top3["labels"]) == len(num_clust)*3)

#     combined_top3_less_cols = combined_top3_sortedbylabel[["justabstract", "title", "abv_author", "probs", "labels"]]
#     combined_top3_less_cols.to_csv(total_savepath + "_less_cols.csv")

#     return combined_top3_sortedbylabel

def get_top5_probability(sorted_data, num_clust, savepath, hdbscanparams = [5, 5], umap_params=[15,0.1]): # get the papers with the top 5 probabilities in the cluster
    print("Getting top 5")
    pd.set_option('display.max_columns', None)
    # Save Path 
    total_savepath = savepath + "abstract_combinedtop5_" + str(umap_params[0]) + "_" + str(umap_params[1]) + "_" +str(hdbscanparams[0]) + "_" + str(hdbscanparams[1])

    # Get Cluster Data
    combined_top5_cols = list(sorted_data.columns)
    combined_top5 = pd.DataFrame(columns = combined_top5_cols)

    for clust in num_clust:
        clust_df = get_cluster_df(sorted_data, clust) # get data per cluster
        # for clust_df, sort by highest probability 
        clust_df_sort = clust_df.sort_values(by=['probs'], ascending = False)

        # extract top 5
            # note there can be more than 5 with prob = 1 (and the ordering is arbitrary, I am just picking 5)
        clust_df_top5 = clust_df_sort.iloc[0:5, :]

        # Combine back to one dataframe 
        combined_top5 = pd.concat([combined_top5, clust_df_top5])
    # Sort by label
    combined_top5_sortedbylabel = combined_top5.sort_values(by=["labels"])
    combined_top5_sortedbylabel.to_csv(total_savepath + ".csv")
    print(len(combined_top5["labels"]) == len(num_clust)*5)

    combined_top5_less_cols = combined_top5_sortedbylabel[["justabstract", "title", "abv_author", "probs", "labels"]]
    combined_top5_less_cols.to_csv(total_savepath + "_less_cols.csv")

    return combined_top5_sortedbylabel



def plot_clusters(data_fromHDBSCAN, cent_dimred, savepath, hdbscanparams = [5, 5], umap_params=[15,0.1], label=True, title_add = ""): # Label clusters at the centroid
    # Noise
    noise = data_fromHDBSCAN[data_fromHDBSCAN["labels"]==-1]
    # Cluster data
    clus_data = data_fromHDBSCAN[data_fromHDBSCAN["labels"]!=-1]
    # Make cluster plot
    plt.figure(figsize=(10,8))
    plt.scatter(noise["x"], noise["y"], color = "black")
    plt.scatter(clus_data["x"], clus_data["y"], c = clus_data["labels"], alpha = clus_data["probs"], cmap = "tab20")
    if label == True:
        for clust in cent_dimred.keys(): #skip noise ie -1
            if clust != -1:
                plt.annotate(text = clust, 
                            xy = cent_dimred[clust],
                            xytext=(8,8),
                            textcoords='offset points',
                            # horizontalalignment='center',
                            # verticalalignment='center',
                            size=7, weight='bold',
                            color='black', 
                            backgroundcolor='white') 
        savefig = savepath[0] + "abstracts_hbscan_" + str(umap_params[0]) + "_" + str(umap_params[1]) + "_" +str(hdbscanparams[0]) + "_" + str(hdbscanparams[1]) + "_wlabs_" + savepath[1] + ".png"
        # savefig = "Abstract_Modeling/CGT/figs/abstracts_hbscan_defaultparams_wlabs.png"
    else:
        savefig = savepath[0] + "abstracts_hbscan_" + str(umap_params[0]) + "_" + str(umap_params[1]) + "_" +str(hdbscanparams[0]) + "_" + str(hdbscanparams[1]) + "_" + savepath[1] + ".png"
        # savefig = "Abstract_Modeling/CGT/figs/abstracts_hbscan_defaultparams.png"
        
    params_text = r'$\underline{UMAP Parameters}$' + "\n" + "n_neighbors = " + str(umap_params[0]) + "\n" + "min_dist = " + str(umap_params[1]) + "\n\n" + r'$\underline{HDBSCAN Parameters}$' + "\n" + "min_cluster_size = " + str(hdbscanparams[0]) + "\n" + "min_samples = " + str(hdbscanparams[1])
    # params_text = "min_cluster_size = " + str(hdbscanparams[0]) + "\n" + "min_samples = " + str(hdbscanparams[1])

    box = {'facecolor': 'none', 'edgecolor': 'black','boxstyle': 'round'}
    xmin, xmax, ymin, ymax = plt.axis()
    plt.text(xmax+0.1, (ymax+ymin)/2, params_text, fontsize= "medium", bbox=box)

    plt.xlabel("Dimension 1")
    plt.ylabel("Dimension 2")
    plt.title("Unsupervised Clustering of Abstract Data" + "\n" + title_add)
    plt.savefig(savefig, bbox_inches='tight')
    plt.close()


def soft_plot_clusters(data_fromHDBSCAN, hdbscanparams, umap_params, savepath, title_add = ""):
    plt.figure(figsize=(10,8))
    plt.scatter(data_fromHDBSCAN["x"], data_fromHDBSCAN["y"], c = data_fromHDBSCAN["labels"], alpha = data_fromHDBSCAN["max"], cmap = "tab20")

    params_text = r'$\underline{UMAP Parameters}$' + "\n" + "n_neighbors = " + str(umap_params[0]) + "\n" + "min_dist = " + str(umap_params[1]) + "\n\n" + r'$\underline{HDBSCAN Parameters}$' + "\n" + "min_cluster_size = " + str(hdbscanparams[0]) + "\n" + "min_samples = " + str(hdbscanparams[1])
    box = {'facecolor': 'none', 'edgecolor': 'black','boxstyle': 'round'}
    xmin, xmax, ymin, ymax = plt.axis()
    plt.text(xmax+0.1, (ymax+ymin)/2, params_text, fontsize= "medium", bbox=box)

    plt.xlabel("Dimension 1")
    plt.ylabel("Dimension 2")
    plt.title("Unsupervised Clustering of Abstract Data"+ "\n" + title_add)
    savefig = savepath + "abstracts_soft_hbscan_" + str(umap_params[0]) + "_" + str(umap_params[1]) + "_" +str(hdbscanparams[0]) + "_" + str(hdbscanparams[1]) + ".png"
    plt.savefig(savefig, bbox_inches='tight')
    plt.close()

def plot_clusters_wcent(sorteddata_wrepresentative, cent_dimred, savepath, hdbscanparams = [5, 5], umap_params=[15,0.1], label=True, title_add=""):
     # Get Subsets of data - pull out representative ones and plot with marker, plot everything else as normal and remove -1 data
    other_data = sorteddata_wrepresentative[sorteddata_wrepresentative["most_rep"]==0]
    other_data_minus1 = other_data[other_data["labels"]==-1]
    other_data_excminus1 = other_data[other_data["labels"]!=-1]

    rep_data = sorteddata_wrepresentative[sorteddata_wrepresentative["most_rep"]==1]
    # print(rep_data["labels"])
    rep_data = rep_data[rep_data["labels"]!=-1] # don't want rep for noise on plot

    fig, ax = plt.subplots(1,1)
    plt.figure(figsize=(10,8))
    plt.scatter(other_data_minus1["x"], other_data_minus1["y"], color = "black")
    # plt.scatter(other_data_excminus1["x"], other_data_excminus1["y"], color = "black")
    plt.scatter(other_data_excminus1["x"], other_data_excminus1["y"], c = other_data_excminus1["labels"], alpha = other_data_excminus1["probs"], cmap = "tab20", marker = "o", label = "Regular")
    plt.scatter(rep_data["x"], rep_data["y"], c = rep_data["labels"], alpha = rep_data["probs"], cmap = "tab20", marker = "*", s = 150, edgecolors = "black", label = "Representative")
    if label == True:
        for clust in cent_dimred.keys(): #skip noise ie -1
            if clust != -1:
                plt.annotate(text = clust, 
                            xy = cent_dimred[clust],
                            xytext=(8, 8),
                            textcoords='offset points',
                            # horizontalalignment='center',
                            # verticalalignment='center',
                            size=7, weight='bold',
                            color='black', 
                            backgroundcolor='white')
        savefig = savepath[0] + "abstracts_hbscan_" + str(umap_params[0]) + "_" + str(umap_params[1]) + "_" +str(hdbscanparams[0]) + "_" + str(hdbscanparams[1]) + "_wlab_wmostrep" + savepath[1] + ".png"
    else:
        savefig = savepath[0] + "abstracts_hbscan_" + str(umap_params[0]) + "_" + str(umap_params[1]) + "_" +str(hdbscanparams[0]) + "_" + str(hdbscanparams[1]) + "wmostrep" + savepath[1] + ".png"

    params_text = r'$\underline{UMAP Parameters}$' + "\n" + "n_neighbors = " + str(umap_params[0]) + "\n" + "min_dist = " + str(umap_params[1]) + "\n\n" + r'$\underline{HDBSCAN Parameters}$' + "\n" + "min_cluster_size = " + str(hdbscanparams[0]) + "\n" + "min_samples = " + str(hdbscanparams[1])
    # params_text = "min_cluster_size = " + str(hdbscanparams[0]) + "\n" + "min_samples = " + str(hdbscanparams[1])

    box = {'facecolor': 'none', 'edgecolor': 'black','boxstyle': 'round'}
    xmin, xmax, ymin, ymax = plt.axis()
    plt.text(xmax+0.1, (ymax+ymin)/2, params_text, fontsize= "medium", bbox=box)
    
    plt.xlabel("Dimension 1")
    plt.ylabel("Dimension 2")
    plt.title("Unsupervised Clustering of Abstract Data with Centroids" + "\n" + title_add)
    other_mar = Line2D([], [], color='black', marker='o', ls='', label='Regular')
    rep_mar = Line2D([], [], color='black', marker='*', markersize=10, ls='', label='Representative')
    plt.legend(handles=[other_mar, rep_mar])
    plt.savefig(savefig, bbox_inches='tight')
    plt.close()

def combine_cluster_data(sorted_data, num_clust, data_column, rem_list):
    # Create df where each entry is for a single cluster. We combine all the text from the abstracts in each cluster, clean it and get the most frequent words
    cluster_data = pd.DataFrame(index = range(len(num_clust)-1), columns = ["clust_num", "comb_abs", "clean_abs", "clean_abs_str","top_10_words"])
    for clust in num_clust:
        if clust == -1:
            continue
        clust_data = sorted_data[sorted_data["labels"] == clust].reset_index() # get data per cluster
        # print(clust_data)
        
        # Get combined data
        combined_data = ""
        for abs in range(len(clust_data)):
            combined_data += clust_data.loc[abs, data_column]
        
        # Clean that data 
        token_comb_data = nlp(contractions.fix(combined_data))
        clean_data = [] # this creates a list of words, easier to do top 10 freq
        clean_data_str = "" # this creates a string of those same word, easier for tf-idf
        removal = rem_list
        for token in token_comb_data:
            if not token.is_punct and not token.is_stop and not token.is_digit and "\documentclass" not in str(token) and str(token) != ' ':
                word = token.lemma_.lower().strip()
                if word not in removal:
                    clean_data.append(word)
                    clean_data_str = clean_data_str + " " + word
            
    # Top 10 most frequent words in cluster
        word_freq = Counter(clean_data).most_common()[:10]
        word_freq_words = [f for f, s in word_freq]

        # Write out data 
        cluster_data.iloc[clust] = [clust, combined_data, clean_data, clean_data_str, word_freq_words]

    # Calculate TF-IDF data
        # We calculate a TF-IDF for the the whole cluster. IE concat all documents from one cluster to a single document (like we do for the top 10 words), then calculate TF-IDF as usual the cluster of documents turned single document - https://arxiv.org/pdf/2203.05794v1
        # We want the top 10 highest Tf-IDF scores for each document 
    tf_vect = TfidfVectorizer()
    # get tf-idf matrix
    tf_matrix = tf_vect.fit_transform(cluster_data["clean_abs_str"]).toarray()  # give it column with each entry as combined cleaned data (type pandas series), shape (numcolumns, xxx )
    get_words = tf_vect.get_feature_names_out() # each words refers to a column of tf_matrix

    tf_df = pd.DataFrame(columns=["top10_tfidf", "top10_tfidfvalues"], index=range(tf_matrix.shape[0]) )
    for doc_i in range(tf_matrix.shape[0]): # tf_matrix maintans document order
        doc = tf_matrix[doc_i, ]
        top10_indices = np.argsort(doc)[::-1][:10]
        tf_df.loc[doc_i, "top10_tfidf"] =  get_words[top10_indices].tolist()
        tf_df.loc[doc_i, "top10_tfidfvalues"] = doc[top10_indices].tolist()

    # Calculate YAKE keyword identifier while I'm here - https://www.markovml.com/blog/yake-keyword-extraction, https://liaad.github.io/yake/
    yake_df = pd.DataFrame(columns=["top10_yake", "top10_yakevalues"], index=range(tf_matrix.shape[0]) )
    keyword_extr = yake.KeywordExtractor(top=10, n=2, stopwords=None) # leaving rest parameters as default
    for i in range(len(cluster_data)):
        kw_ext = keyword_extr.extract_keywords(cluster_data.loc[i, "clean_abs_str"]) # lower score = higher importance
        yake_df.loc[i, "top10_yake"] = [kw for kw, score in kw_ext]
        yake_df.loc[i, "top10_yakevalues"] = [score for kw, score in kw_ext]

    cluster_data = pd.concat([cluster_data, tf_df, yake_df], axis=1)

    return cluster_data  


def main(args):
    if args.data == "abs_removed":
        ################## ABSTRACT DATA (NO REPS) DISCIPLINE REMOVED ###############################
        print("--------ABSTRACT DATA NO REPS DISCIPLINE REMOVED--------")
        
        umap_par = [10,0.1] #default is set in function, also [15,0.1]
        hdbscan_par = [10,5] #default is set in function, also [5,5]
        data_path = "Abstract_Modeling/CGT/DisciplineData/data/removed/"
        fig_path = "Abstract_Modeling/CGT/DisciplineData/figs/removed/"

        data_wembeds = pd.read_pickle("Abstract_Modeling/CGT/DisciplineData/data/abstract_dd_output.pkl")
        print(data_wembeds.head())
        data_wembeds["og"] = data_wembeds["og"].astype(int)
    
        # Add UMAP Reduced Data as X,Y columns in data set
            # REDUCED DATA IS STILL IN X,Y - we just passed the remove_embed col
        data_wdatared_removed = run_UMAP(data_wembeds, "remove_embed", 2, umap_par)
        just_plot_absdata(data_wdatared_removed, "x", "y", [fig_path, "removed"], umap_par, title_add = "Removed Data")

        # Run HDBSCAN
        data_wlabsprobs_removed, _ = run_HDBSCAN(data_wdatared_removed, hdbscan_par)
        num_clust = data_wlabsprobs_removed["labels"].unique().tolist() # number of cluster labels
        num_clust.sort()
        print(type(num_clust[0]))

        data_sorted_removed = data_wlabsprobs_removed.sort_values(by=['labels'])
        param_path =  str(umap_par[0]) + "_" + str(umap_par[1]) + "_" +str(hdbscan_par[0]) + "_" + str(hdbscan_par[1])
        data_sorted_removed.to_csv(data_path + "abstract_hdbscan_sorted_dd_removed" + param_path + ".csv") 

        # Calculate the centriods # use dim red for plotting, use embed for other calculations in step 2
        cent_dimred, cent_fullembed = calc_centroids(data_sorted_removed, num_clust, "remove_embed")

        # Plot the clusters from HDBSCAN with and without labels
        plot_clusters(data_wlabsprobs_removed, cent_dimred, [ fig_path, "removed"], hdbscan_par, umap_par, label=True, title_add = "Removed Data") 
        plot_clusters(data_wlabsprobs_removed, cent_dimred,  [fig_path, "removed"], hdbscan_par, umap_par,label=False, title_add = "Removed Data")   

        # Get most representative abstract with full embed centroids
        data_sorted_wrepres_removed = get_mostrepresent_abst(data_sorted_removed, cent_dimred, num_clust)
        print(data_sorted_wrepres_removed)
        print(data_sorted_wrepres_removed[data_sorted_wrepres_removed["most_rep"]==1])
        data_sorted_wrepres_removed[data_sorted_wrepres_removed["most_rep"]==1].to_csv(data_path + "abstract_hdbscan_wmostrep_removed" + param_path +".csv") 

        # Get top 3 papers by highest probability in the cluster
        # get_top3_probability(data_sorted_removed, num_clust, data_path, hdbscan_par, umap_par)
        get_top5_probability(data_sorted_removed, num_clust, data_path, hdbscan_par, umap_par)

        # Plot the data with and without centroids
            # centroid are calculated with full embeddings, but plotted with dimension reduced embeddings
        plot_clusters_wcent(data_sorted_wrepres_removed, cent_dimred,[ fig_path, "removed"], hdbscan_par, umap_par,  label=True, title_add = "Removed Data")
        
        plot_clusters_wcent(data_sorted_wrepres_removed, cent_dimred, [ fig_path, "removed"],hdbscan_par, umap_par, label=False, title_add = "Removed Data")

        # Data combined per cluster
        removal_list = ["student", "university", "college", "education", "teach", "teaching", "undergraduate", "course", "learning", "learn", "research", "design", "study", "practice" ]        
        data_bycluster = combine_cluster_data(data_sorted_wrepres_removed, num_clust, "removed", removal_list)
        data_bycluster[["clust_num", "top_10_words", "top10_tfidf", "top10_tfidfvalues", "top10_yake", "top10_yakevalues"]].to_csv(data_path + "abstract_topwords_removed" + param_path + ".csv") 
        for i in range(len(data_bycluster)):
            print("Top10Freq Cluster ", i, data_bycluster.loc[i, "top_10_words"])
            print("Top10TFIDF Cluster ", i, data_bycluster.loc[i, "top10_tfidf"])
            print("Top10Yake Cluster ", i, data_bycluster.loc[i, "top10_yake"])

        # Print data with abstract and cluster
        # pd.set_option('display.max_columns', None)
        # pd.set_option('display.max_rows', None)
        # print(data_sorted_removed[["title_abstract","labels"]])

        # MAKE A Comprehensive File and Pkl it out
            # Start with most rep column, add in centroids (same for all rows in the same cluster)
        data_sorted_wrepres_removed["centroids"] = [(0.00,0.0)] * len(data_sorted_wrepres_removed)

        for i in range(len(data_sorted_wrepres_removed)): 
            # This is going to go in 0-len in order, the data is not in order bc its sorted by cluster number, but thats okay bc we are doing each individually. 
            clust_on = data_sorted_wrepres_removed.loc[i, "labels"]
            curr0, curr1 = data_sorted_wrepres_removed.loc[i, "centroids"]
            new_tuple = (curr0 + cent_dimred[clust_on][0], curr1 + cent_dimred[clust_on][1])
            data_sorted_wrepres_removed.at[i, "centroids"] = new_tuple   
        print(data_sorted_wrepres_removed[["labels", "centroids"]].head())

        data_sorted_wrepres_removed = data_sorted_wrepres_removed.reset_index()
        data_sorted_wrepres_removed.to_csv(data_path + "abstract_hdbscan_removed_TOTAL" + param_path +".csv") 
        data_sorted_wrepres_removed.to_pickle(data_path + "abstract_hdbscan_removed_TOTAL" + param_path +".pkl") 


    if args.data == "abs_replaced":
        ################## ABSTRACT DATA (NO REPS)  DISCIPLINE REPLACED ###############################
        print("--------ABSTRACT DATA NO REPS  DISCIPLINE REPLACED --------")

        umap_par = [10,0.1] #default is set in function, also [15,0.1]
        hdbscan_par = [10,5] #default is set in function, also [5,5]
        data_path = "Abstract_Modeling/CGT/DisciplineData/data/replaced/"
        fig_path = "Abstract_Modeling/CGT/DisciplineData/figs/replaced/"

        data_wembeds = pd.read_pickle("Abstract_Modeling/CGT/DisciplineData/data/abstract_dd_output.pkl")
        print(data_wembeds.head())
        data_wembeds["og"] = data_wembeds["og"].astype(int)
    
        # Add UMAP Reduced Data as X,Y columns in data set
        data_wdatared_replaced = run_UMAP(data_wembeds, "replace_embed", 2, umap_par)
        just_plot_absdata(data_wdatared_replaced, "x", "y", [fig_path, "replaced"], umap_par, title_add = "Replaced Data")

        # Run HDBSCAN
        data_wlabsprobs_replaced, _ = run_HDBSCAN(data_wdatared_replaced, hdbscan_par)
        num_clust = data_wlabsprobs_replaced["labels"].unique().tolist() # number of cluster labels
        num_clust.sort()

        data_sorted_replaced = data_wlabsprobs_replaced.sort_values(by=['labels'])
        param_path =  str(umap_par[0]) + "_" + str(umap_par[1]) + "_" +str(hdbscan_par[0]) + "_" + str(hdbscan_par[1])
        data_sorted_replaced.to_csv(data_path + "abstract_hdbscan_sorted_dd_replaced" + param_path + ".csv") 

        # Calculate the centriods # use dim red for plotting, use embed for other calculations in step 2
        cent_dimred, cent_fullembed = calc_centroids(data_sorted_replaced, num_clust, "replace_embed")

        # Plot the clusters from HDBSCAN with and without labels
        plot_clusters(data_wlabsprobs_replaced, cent_dimred, [ fig_path, "replaced"], hdbscan_par, umap_par,label=True, title_add = "Replaced Data") 
        plot_clusters(data_wlabsprobs_replaced, cent_dimred,  [fig_path, "replaced"], hdbscan_par, umap_par,label=False, title_add = "Replaced Data")   

        # Get most representative abstract with full embed centroids
        data_sorted_wrepres_replaced = get_mostrepresent_abst(data_sorted_replaced, cent_dimred, num_clust)
        print(data_sorted_wrepres_replaced)
        print(data_sorted_wrepres_replaced[data_sorted_wrepres_replaced["most_rep"]==1])
        data_sorted_wrepres_replaced[data_sorted_wrepres_replaced["most_rep"]==1].to_csv(data_path + "abstract_hdbscan_wmostrep_replaced" + param_path +".csv")

        # Get top 3 papers by highest probability in the cluster
        # get_top3_probability(data_sorted_replaced, num_clust, data_path, hdbscan_par, umap_par)
        get_top5_probability(data_sorted_replaced, num_clust, data_path, hdbscan_par, umap_par)

        # Plot the data with and without centroids
            # centroid are calculated with full embeddings, but plotted with dimension reduced embeddings
        plot_clusters_wcent(data_sorted_wrepres_replaced, cent_dimred, [ fig_path, "replaced"], hdbscan_par, umap_par, label=True, title_add = "Replaced Data")

        plot_clusters_wcent(data_sorted_wrepres_replaced, cent_dimred, [ fig_path, "replaced"],hdbscan_par, umap_par, label=False, title_add = "Replaced Data")

        # Data combined per cluster
        removal_list = ["student", "university", "college", "education", "teach", "teaching", "undergraduate", "course", "learning", "learn", "research", "design", "study", "practice", "discipline"]
        data_bycluster = combine_cluster_data(data_sorted_wrepres_replaced, num_clust, "replaced", removal_list)
        data_bycluster[["clust_num", "top_10_words", "top10_tfidf", "top10_tfidfvalues", "top10_yake", "top10_yakevalues"]].to_csv(data_path + "abstract_topwords_replaced" + param_path + ".csv") 

        for i in range(len(data_bycluster)):
            print("Top10Freq Cluster ", i, data_bycluster.loc[i, "top_10_words"])
            print("Top10TFIDF Cluster ", i, data_bycluster.loc[i, "top10_tfidf"])
            print("Top10Yake Cluster ", i, data_bycluster.loc[i, "top10_yake"])

         # MAKE A Comprehensive File and Pkl it out
            # Start with most rep column, add in centroids (same for all rows in the same cluster)
        # data_sorted_wrepres_replaced["centroids"] = [(0.00,0.0)] * len(data_sorted_wrepres_replaced)

        # for i in range(len(data_sorted_wrepres_replaced)): 
        #     # This is going to go in 0-len in order, the data is not in order bc its sorted by cluster number, but thats okay bc we are doing each individually. 
        #     clust_on = data_sorted_wrepres_replaced.loc[i, "labels"]
        #     curr0, curr1 = data_sorted_wrepres_replaced.loc[i, "centroids"]
        #     new_tuple = (curr0 + cent_dimred[clust_on][0], curr1 + cent_dimred[clust_on][1])
        #     data_sorted_wrepres_replaced.at[i, "centroids"] = new_tuple   
        # print(data_sorted_wrepres_replaced[["labels", "centroids"]].head())
        
        # data_sorted_wrepres_replaced.to_csv(data_path + "abstract_hdbscan_replaced_TOTAL" + param_path +".csv") 
        # data_sorted_wrepres_replaced.to_pickle(data_path + "abstract_hdbscan_replaced_TOTAL" + param_path +".pkl") 

    if args.data == "abs_param":
        ################## ABSTRACT DATA (NO REPS) PARAMETER TESTING ###############################
        print("--------ABSTRACT DATA NO REPS PARAMETER TESTING--------")
        data_wembeds = pd.read_pickle("Abstract_Modeling/CGT/DisciplineData/data/abstract_dd_output.pkl")
        
        data_wembeds["og"] = data_wembeds["og"].astype(int)
    
        # Parameter Testing with UMAP
            # Running some 3D plots with default parameters
        if args.paramtest == "umap":
            print("--------PARAMETER TESTING: UMAP Starting--------")
            # Parameter Testing
            # GOAL: want to balance local and global structure
            n_neigh = [5, 10, 15, 20] # capturing structure with components
            min_dist = [0.0, 0.1, 0.25] # how clumpy the points are
            num_dim = 2
            fig_path_rem = "Abstract_Modeling/CGT/DisciplineData/ParameterTesting/UMAP_only/removed/"
            fig_path_rep = "Abstract_Modeling/CGT/DisciplineData/ParameterTesting/UMAP_only/replaced/"


            for n in n_neigh:
                for d in min_dist:
                    print("Running:", n, d)
                    # REMOVED
                    data_wdatared_rem = run_UMAP(data_wembeds, "remove_embed", num_dim, umap_params = [n,d] )
                    just_plot_absdata(data_wdatared_rem, "x", "y", [fig_path_rem, "removed"], umap_params = [n,d], title_add = "Removed Data")
                    # REPLACED
                    data_wdatared_rep = run_UMAP(data_wembeds, "replace_embed", num_dim, umap_params = [n,d] )
                    just_plot_absdata(data_wdatared_rep, "x", "y", [fig_path_rep, "replaced"], umap_params = [n,d], title_add = "Replaced Data")
            
            print("--------PARAMETER TESTING: UMAP Finished--------")

        if args.paramtest == "hdbscan":
            print("--------PARAMETER TESTING: HDBSCAN Starting--------")
            # Parameter Testing with HDBSCAN based on UMAP above
            # UMAP Parameters - n_neigh, min_dist
            num_dim = 2
            umap_total_params = [[5, 0.1],[10, 0.1], [15, 0.1]] # Choosing same as before, after reviewing umap pictures
            # Parameters to test
            min_cl_size = [5, 10, 15] # smallest group to be cluster
            min_samp = [3, 5, 10] # conservativeness of clusters  

            # Removed Output Data
            savepath_rem = "Abstract_Modeling/CGT/DisciplineData/ParameterTesting/HDBSCAN/removed/"
            hdbscan_outputs_rem = open(savepath_rem + 'hdbscan_outputs_removed.txt', 'w')
            hdbscan_outputs_rem.write("n_neighbors, min_dist, min_cluster_size, min_samples, noise_percentage, relative_validity \n")

            # Replaced Output Data
            savepath_rep = "Abstract_Modeling/CGT/DisciplineData/ParameterTesting/HDBSCAN/replaced/"
            hdbscan_outputs_rep = open(savepath_rep + 'hdbscan_outputs_replaced.txt', 'w')
            hdbscan_outputs_rep.write("n_neighbors, min_dist, min_cluster_size, min_samples, noise_percentage, relative_validity \n")

            for u in umap_total_params:
                for c in min_cl_size:
                    for s in min_samp:
                        ############### REMOVED DATA ###############
                        data_umap_rem = run_UMAP(data_wembeds, "remove_embed", num_dim, umap_params = u )
                        data_fromHDBSCAN_rem, rel_val_rem = run_HDBSCAN(data_umap_rem, hdbscan_params = [c,s])
                        noise_perc_rem = sum(data_fromHDBSCAN_rem["labels"] > -1)/ len(data_fromHDBSCAN_rem["labels"]) # Count percentage of non noise

                        # Sort data and get centroid for labeling
                        num_clust_rem = data_fromHDBSCAN_rem["labels"].unique().tolist() # number of cluster labels
                        num_clust_rem.sort()

                        data_sorted_rem = data_fromHDBSCAN_rem.sort_values(by=['labels'])
                        data_towrite_rem = data_sorted_rem.iloc[:, ~data_sorted_rem.columns.isin(['remove_embed', 'x', 'y'])]
                        data_towrite_rem.to_csv(savepath_rem+"cluster_data/abstract_hdbscan_sorted_" + str(u[0]) + "_" + str(u[1]) + "_" +str(c) + "_" + str(s) + ".csv") # write out data without probabilities

                        cent_dimred_rem, cent_fullembed_rem = calc_centroids(data_sorted_rem, num_clust_rem, "remove_embed")
                        plot_clusters(data_fromHDBSCAN_rem, cent_dimred_rem, savepath=[savepath_rem+"figs/", "removed"], hdbscanparams = [c,s], umap_params=u, label=True, title_add = "Removed Data")# make plot
                        hdbscan_outputs_rem.write(str(u[0]) + "," + str(u[1]) + "," + str(c) + "," + str(s) + "," + str(noise_perc_rem) + "," + str(rel_val_rem) + "\n")


                        ################ REPLACED DATA ###############
                        data_umap_rep = run_UMAP(data_wembeds, "replace_embed", num_dim, umap_params = u )
                        data_fromHDBSCAN_rep, rel_val_rep = run_HDBSCAN(data_umap_rep, hdbscan_params = [c,s])
                        noise_perc_rep = sum(data_fromHDBSCAN_rep["labels"] > -1)/ len(data_fromHDBSCAN_rep["labels"]) # Count percentage of non noise

                        # Sort data and get centroid for labeling
                        num_clust_rep = data_fromHDBSCAN_rep["labels"].unique().tolist() # number of cluster labels
                        num_clust_rep.sort()

                        data_sorted_rep = data_fromHDBSCAN_rep.sort_values(by=['labels'])
                        data_towrite_rep = data_sorted_rep.iloc[:, ~data_sorted_rep.columns.isin(['replace_embed', 'x', 'y'])]
                        data_towrite_rep.to_csv(savepath_rep+"cluster_data/abstract_hdbscan_sorted_" + str(u[0]) + "_" + str(u[1]) + "_" +str(c) + "_" + str(s) + ".csv") # write out data without probabilities

                        cent_dimred_rep, cent_fullembed_rep = calc_centroids(data_sorted_rep, num_clust_rep, "replace_embed")
                        plot_clusters(data_fromHDBSCAN_rep, cent_dimred_rep, savepath=[savepath_rep+"figs/", "replaced"], hdbscanparams = [c,s], umap_params=u, label=True, title_add = "Replaced Data")# make plot
                        hdbscan_outputs_rep.write(str(u[0]) + "," + str(u[1]) + "," + str(c) + "," + str(s) + "," + str(noise_perc_rep) + "," + str(rel_val_rep) + "\n")

            hdbscan_outputs_rem.close()
            hdbscan_outputs_rep.close()


            # Removed Output Data
            savepath_rem = "Abstract_Modeling/CGT/DisciplineData/ParameterTesting/softHDBSCAN/removed/"
            soft_hdbscan_outputs_rem = open(savepath_rem + 'softhdbscan_outputs_removed.txt', 'w')
            soft_hdbscan_outputs_rem.write("n_neighbors, min_dist, min_cluster_size, min_samples \n")

            # Replaced Output Data
            savepath_rep = "Abstract_Modeling/CGT/DisciplineData/ParameterTesting/softHDBSCAN/replaced/"
            soft_hdbscan_outputs_rep = open(savepath_rep + 'softhdbscan_outputs_replaced.txt', 'w')
            soft_hdbscan_outputs_rep.write("n_neighbors, min_dist, min_cluster_size, min_samples \n")

            # For soft regular clustering
            for u in umap_total_params:
                for c in min_cl_size:
                    for s in min_samp:
                        ############### REMOVED DATA ###############
                        softdata_umap_rem = run_UMAP(data_wembeds, "remove_embed", num_dim, umap_params = u )
                        softdata_fromHDBSCAN_rem = run_soft_HDBSCAN(softdata_umap_rem, soft_hdbscan_params = [c,s])

                        softdata_sorted_rem = softdata_fromHDBSCAN_rem.sort_values(by=['labels'])
                        softdata_towrite_rem = softdata_sorted_rem.iloc[:, ~softdata_sorted_rem.columns.isin(['remove_embed', 'x', 'y'])]
                        softdata_towrite_rem.to_csv(savepath_rem+"cluster_data/abstract_softhdbscan_sorted_" + str(u[0]) + "_" + str(u[1]) + "_" +str(c) + "_" + str(s) + ".csv") # write out data without probabilities

                        soft_plot_clusters(softdata_fromHDBSCAN_rem,  hdbscanparams = [c,s], umap_params=u, savepath=savepath_rem+"figs/", title_add = "Removed Data")
                        soft_hdbscan_outputs_rem.write(str(u[0]) + "," + str(u[1]) + "," + str(c) + "," + str(s) + "\n")

                        ############### REPLACED DATA ###############
                        softdata_umap_rep = run_UMAP(data_wembeds, "replace_embed", num_dim, umap_params = u )
                        softdata_fromHDBSCAN_rep = run_soft_HDBSCAN(softdata_umap_rep, soft_hdbscan_params = [c,s])

                        softdata_sorted_rep = softdata_fromHDBSCAN_rep.sort_values(by=['labels'])
                        softdata_towrite_rep = softdata_sorted_rep.iloc[:, ~softdata_sorted_rep.columns.isin(['replace_embed', 'x', 'y'])]
                        softdata_towrite_rep.to_csv(savepath_rep+"cluster_data/abstract_softhdbscan_sorted_" + str(u[0]) + "_" + str(u[1]) + "_" +str(c) + "_" + str(s) + ".csv") # write out data without probabilities

                        soft_plot_clusters(softdata_fromHDBSCAN_rep,  hdbscanparams = [c,s], umap_params=u, savepath=savepath_rep+"figs/", title_add = "Replaced Data")
                        soft_hdbscan_outputs_rep.write(str(u[0]) + "," + str(u[1]) + "," + str(c) + "," + str(s) + "\n")              
                       
            soft_hdbscan_outputs_rem.close()
            soft_hdbscan_outputs_rep.close()
            print("--------PARAMETER TESTING: HDBSCAN Finished--------")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="CGT abstract", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("-d", "--data", choices = ["abs_removed", "abs_replaced", "abs_param"],  help="Abstract Discipline Data Removed, Abstract Discipline Data Replaced, Parameter Testing")
    parser.add_argument("-pt", "--paramtest", choices = ["umap", "hdbscan"],  help="Run Parameter Testing for: UMAP, HDBSCAN")
    args = parser.parse_args()
    config = vars(args)
    print(config)
    main(args)


