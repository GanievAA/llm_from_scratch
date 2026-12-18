import re


class BaseTokenizer:
    def __init__(self, max_vocab_length=1_000):
        self.max_vocab_length = max_vocab_length
        self.base_vocab = []
        self.token_to_idx = {}
        self.idx_to_token = {}
        self.special_tokens = ['<unk>', '<pad>', '<bos>', '<eos>', '<|im_start|>user', '<|im_end|>', '<|im_start|>assistant']

    def split_special(self, text):
        text = re.split(pattern=r'(<\|im_start\|>user|<\|im_end\|>|<\|im_start\|>assistant)', string=text)
        return [x for x in text if x]
    
    def build_vocab(self, training_text):
        chunks = self.split_special(training_text)
        pre_tokenized_text = []
        for chunk in chunks:
            if chunk in self.special_tokens:
                continue
            else:
                pre_tokenized_text.extend(self.pre_tokenize(self.normalize(chunk)))

        unique_words_and_elems = sorted(set(pre_tokenized_text))
        base_vocab = list(self.special_tokens)
        for word in unique_words_and_elems:
            for token in word:
                if token not in base_vocab:
                    base_vocab.append(token)

        pre_tokenized_list_elems = [list(elem) for elem in pre_tokenized_text]
        while len(base_vocab) < self.max_vocab_length:
            count_dict = {}
            for elem in pre_tokenized_list_elems:
                for i in range(len(elem) - 1):
                    if (elem[i], elem[i + 1]) not in count_dict:
                        count_dict[(elem[i], elem[i + 1])] = 1
                    else:
                        count_dict[(elem[i], elem[i + 1])] += 1

            max_count = max(count_dict.values()) if count_dict != {} else 0
            if max_count <= 1:
                break
            for k, v in count_dict.items():
                if v == max_count and v >= 2:
                    winner = "".join(k)
                    base_vocab.append(winner)
                    break

            pre_tokenized_list_elems = self.merge(pre_tokenized_list_elems, winner)
        self.base_vocab = base_vocab
        self.token_to_idx = {token: idx for idx, token in enumerate(base_vocab)}
        self.idx_to_token = {idx: token for token, idx in self.token_to_idx.items()}
        return None

    def encode(self, raw_text, add_eos=True, add_bos=True):
        chunks = self.split_special(raw_text)
        idx_text = []
        for chunk in chunks:
            if chunk in self.special_tokens:
                idx_text.append(self.token_to_idx[chunk])
            else:
                raw_text = []
                raw_text.extend(self.pre_tokenize(self.normalize(chunk)))
 
                raw_text_list = [list(elem) for elem in raw_text]
                for token in self.base_vocab:
                    if len(token) == 1 or token in self.special_tokens:
                        continue
                    raw_text_list = self.merge(raw_text_list, winner=token)
        
                for elem in raw_text_list:
                    for token in elem:
                        idx_text.append(self.token_to_idx.get(token, self.token_to_idx['<unk>']))
        if add_eos == True and add_bos == True:
            return [self.token_to_idx['<bos>']] + idx_text + [self.token_to_idx['<eos>']]
        elif add_eos == False and add_bos == True:
            return [self.token_to_idx['<bos>']] + idx_text
        elif add_eos == True and add_bos == False:
            return idx_text + [self.token_to_idx['<eos>']]
        else:
            return idx_text

    def decode(self, sequence_ids):
        decoded_tokens = []
        for idx in sequence_ids:
            if self.idx_to_token[idx] in self.special_tokens:
                decoded_tokens.append(self.idx_to_token[idx])
            else:
                decoded_tokens.append(self.idx_to_token[idx].replace('_', ' '))
        return "".join(decoded_tokens)

    def normalize(self, text):
        text = ' ' + text
        text = re.sub(r"([.,!&?:;])([a-zA-Zа-яА-ЯёЁ])", r"\1" + " " + r"\2", string=text)
        return text.replace(" ", "_").lower()

    def pre_tokenize(self, text):
        return re.split(pattern='(?<=_)', string=text)

    def merge(self, pre_tokenized_list_elems, winner):
        for idx, elem in enumerate(pre_tokenized_list_elems):
            skip_idx = -1
            new_elem = []
            elem_length = len(elem)
            if elem_length >= 2:
                for i in range(elem_length):
                    if i == skip_idx:
                        continue
                    if i == elem_length - 1:
                        new_elem.append(elem[i])
                    elif elem[i] + elem[i + 1] == winner:
                        new_elem.append(winner)
                        skip_idx = i + 1
                    else:
                        new_elem.append(elem[i])
            else:
                new_elem = elem
            pre_tokenized_list_elems[idx] = new_elem
        return pre_tokenized_list_elems
