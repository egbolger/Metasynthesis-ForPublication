import pandas as pd
import numpy as np
import contractions # https://github.com/kootenpv/contractions
import re
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

# DATA CLEANING

# Read in data to remove and set up
def set_word_data(word_path, two_words = False):
    with open(word_path) as f:
        word_list = [line.rstrip() for line in f]

    if two_words == True:
        # Create sublist for two words
        subword_list = []
        for word in word_list:
            if " " in word:
                split_word = word.split(" ")
                subword_list.append(split_word)
            else:
                subword_list.append(word)
        return subword_list
    else:
        return word_list
    

# Remove/Replace disciplinary words
# Find two words
def find_twowords(single_abs, two_data):
    twoword_indices = [] # list of indices to remove
    for word_idx in range(0, len(single_abs)-2): # abs in list form with words and punctuation
       for twoword in two_data:
            if single_abs[word_idx].lower() == twoword[0]: # if the first words match, check second word
                if (single_abs[word_idx+1] == ' ' or single_abs[word_idx+1] == '-' ) and single_abs[word_idx+2].lower() == twoword[1]: 
                    if single_abs[word_idx+3] == ' ': # next word is space, remove it, else keep whatever other character
                        twoword_indices.append([word_idx, word_idx+1, word_idx+2, word_idx+3]) # append word, space, word, and space
                    else:
                        twoword_indices.append([word_idx, word_idx+1, word_idx+2]) # append word, space, word
    return twoword_indices
 
# Find single words
def find_oneword(single_abs, one_data):
    noone_indices = []
    for word_idx in range(len(single_abs)): # abs in list form with words and punctuation
        for oneword in one_data:
            if single_abs[word_idx].lower() == oneword: # if words match
                if single_abs[word_idx+1] == " ": 
                    noone_indices.append([word_idx, word_idx+1]) # append word, space
                else:
                    noone_indices.append([word_idx]) # append word

    return noone_indices

def remove_words(single_abs, two_data, one_data):
    # Remove two words
    twoword_indices = find_twowords(single_abs, two_data)
    twoword_indices_unzipped = [idx for idxlist in twoword_indices for idx in idxlist] # unzip 
    notwo_words = [single_abs[i] for i in range(len(single_abs)) if i not in twoword_indices_unzipped]

    # Remove one word
    oneword_indices = find_oneword(notwo_words, one_data)
    oneword_indices_unzipped = [idx for idxlist in oneword_indices for idx in idxlist] # unzip 
    noone_words = [notwo_words[i] for i in range(len(notwo_words)) if i not in oneword_indices_unzipped]
    return noone_words

def replace_words(single_abs, word_indices):
    single_abs_org = single_abs.copy()
    last_idx = len(word_indices) # amount of index sets to loop over

    for idx in range(last_idx - 1, -1, -1): # go from the right (doesn't affect single_abs at each iter)
        word_idxs = word_indices[idx]

        if len(word_idxs) == 1: # ie word at end of sentence
            ends_in_space = False
        else:
            ends_in_space = single_abs[word_idxs[-1]] ==  " "
        starting_idx = word_idxs[0]

        del single_abs[starting_idx:( word_idxs[-1] + 1)] # delete all at the indices
        single_abs.insert(starting_idx, "discipline") # insert at starting index

        if ends_in_space: # if ends in space, add extra space
            single_abs.insert(starting_idx + 1, " ")
    return single_abs

    # data = ["Chemistry", " ", "Cat", " ", "Electrical", " ", "Engineering", " ", "dog"]-> [[4,5,6,7]]


# Remake the string from list to do embedding
def recreate_abstract(abs_data_list):
    abs_str = ""
    for entry in abs_data_list:
        abs_str += entry
    return abs_str

def get_remove_words_data(abs_data, oneword_data, twoword_data):
    removed_list = []
    for abs_idx in range(len(abs_data)):
        abs = abs_data.loc[abs_idx, "title_abstract"]
        split_abs = re.split('(\W)', abs)# split by punctuation bit keep it - ie word
        abs_remove = remove_words(split_abs, twoword_data, oneword_data)
        abs_remove_re = recreate_abstract(abs_remove)

        removed_list.append(abs_remove_re)
    
        # if abs_idx == 104:
        #     print(abs_remove_re) # cs, software engineering
        #     print("\n")
        # if abs_idx == 106:
        #     print(abs_remove_re) # engineering
        #     print("\n")
        # if abs_idx == 113:
        #     print(abs_remove_re) # stats
        #     print("\n")
        # if abs_idx == 192:
        #     print(abs_remove_re) # pre-calc
        #     print("\n")
        # if abs_idx == 196:
        #     print(abs_remove_re) # pre-calculus, precalculus
        #     print("\n")
        # if abs_idx == 647:
        #     print(abs_remove_re) # physical chemistry, chemical
    return removed_list  

# Replace disciplinary words
def get_replace_words_data(abs_data, oneword_data, twoword_data):
    replaced_list = []
    for abs_idx in range(len(abs_data)):
        abs = abs_data.loc[abs_idx, "title_abstract"]
        split_abs = re.split('(\W)', abs)# split by punctuation bit keep it - ie word
        twoword_indices = find_twowords(split_abs, twoword_data)
        abs_replace_after2 = replace_words(split_abs, twoword_indices)

        oneword_indices = find_oneword(abs_replace_after2, oneword_data)
        abs_replace = replace_words(abs_replace_after2, oneword_indices)
        abs_replace_re = recreate_abstract(abs_replace)
        replaced_list.append(abs_replace_re)    
    
        # if abs_idx == 104:
        #     print(abs)
        #     print(abs_replace) # cs, software engineering
        # if abs_idx == 106:
        #     print(abs)
        #     print(abs_replace_re) # engineering
        # if abs_idx == 113:
        #     print(abs)
        #     print(abs_replace_re) # stats
        # if abs_idx == 192:
        #     print(abs)
        #     print(abs_replace_re)# pre-calc
        # if abs_idx == 196:
        #     print(abs)
        #     print(abs_replace_re) # pre-calculus, precalculus
        # if abs_idx == 647:
        #     print(abs)
        #     print(abs_replace_re) # physical chemistry, chemical
    return replaced_list  


   ############## EMBEDDINGS ##############
# Get embedding for paragraph
def get_sbert_sentenceembeddings(single_data):
    sbert_model = SentenceTransformer('all-mpnet-base-v2') # https://huggingface.co/sentence-transformers/all-mpnet-base-v2 - using the best performing one for general cases
    return sbert_model.encode(single_data)

    # Create embeddings data -  copied from original data version 
def get_embeddings_data(abs_dataset):
    abs_dataset["cat"] = "abstract"
    abs_dataset["og"] = "1"
    
    # Create new data
    abs_data_withembed_cols = list(abs_dataset.columns)
    abs_data_withembed_cols.append('remove_embed')
    abs_data_withembed_cols.append('replace_embed')

    abs_data_withembed = pd.DataFrame(None, columns = abs_data_withembed_cols,  index = range(len(abs_dataset)))
    
    for abs_idx in tqdm(range(len(abs_dataset))):
        # Get current data
        curr_data = list(abs_dataset.loc[abs_idx]) 
        # Append SBERT embedding
        curr_data.append(get_sbert_sentenceembeddings(abs_dataset.loc[abs_idx, "removed"]))
        curr_data.append(get_sbert_sentenceembeddings(abs_dataset.loc[abs_idx, "replaced"]))

        # Add to new dataframe
        abs_data_withembed.loc[abs_idx] =  curr_data

    print(abs_data_withembed[0:5])
    abs_data_withembed.to_csv("Abstract_Modeling/CGT/DisciplineData/data/abstracts_dd_output.csv")
    abs_data_withembed.to_json("Abstract_Modeling/CGT/DisciplineData/data/abstract_dd_output.json")
    abs_data_withembed.to_pickle("Abstract_Modeling/CGT/DisciplineData/data/abstract_dd_output.pkl")


def main():
     # Loading in data and setting up new df
    bolger_homepath = "/Users/emilybolger/Library/CloudStorage/OneDrive-MichiganStateUniversity/Research/Caballero/Caballero_STEMNLP/Data/Abstract_Data/inclusion_data_finalabstractcut_morecols_correct.csv"
    oneword_path = '/Users/emilybolger/Library/CloudStorage/OneDrive-MichiganStateUniversity/Research/Caballero/Caballero_STEMNLP/Metasynthesis_FacilitatingChange/Abstract_Modeling/CGT/DisciplineData/science_words_oneword.txt'
    twoword_path = '/Users/emilybolger/Library/CloudStorage/OneDrive-MichiganStateUniversity/Research/Caballero/Caballero_STEMNLP/Metasynthesis_FacilitatingChange/Abstract_Modeling/CGT/DisciplineData/science_words_twowords.txt'

    ############ DATA SET UP ################
    # Abstract Data
    abs_data = pd.read_csv(bolger_homepath, index_col=0)
    print(abs_data.loc[104,"title_abstract"], "\n") # software engineering
    print(abs_data.loc[647,"title_abstract"], "\n" ) # physical chemistry, chemical

    # Disciplinary Data
    oneword_data = set_word_data(oneword_path)
    twoword_data = set_word_data(twoword_path, two_words=True)
    print(oneword_data[0:5])
    print(twoword_data[0:5])


    # Removing Disciplinary Data
    print("------- Removing Words -----------")
    abs_data["removed"] = get_remove_words_data(abs_data, oneword_data, twoword_data)
    print(abs_data.loc[104,"removed"], "\n") # software engineering
    print(abs_data.loc[647,"removed"], "\n" ) # physical chemistry, chemical

    # Replacing Disciplinary Data
    print("------- Replacing Words -----------")
    abs_data["replaced"] = get_replace_words_data(abs_data, oneword_data, twoword_data)
    print(abs_data.loc[104,"replaced"], "\n") # software engineering
    print(abs_data.loc[647,"replaced"], "\n" ) # physical chemistry, chemical

    ############ BERT EMBEDDINGS ################
    get_embeddings_data(abs_data)

if __name__ == '__main__':
    main()