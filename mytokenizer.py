import re


class BaseTokenizer:
    def __init__(self, max_vocab_length=1_000):
        self.max_vocab_length = max_vocab_length
        self.base_vocab = []
        self.token_to_idx = {}
        self.idx_to_token = {}

    def build_vocab(self, training_text):
        pre_tokenized_text = self.pre_tokenize(self.normalize(training_text))
        unique_words_and_elems = sorted(set(pre_tokenized_text))
        base_vocab = ['<unk>', '<pad>', '<bos>', '<eos>', '<|im_start|>user', '<|im_end|>', '<|im_start|>assistant']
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

    def encode(self, raw_text, add_eos=True):
        raw_text = self.pre_tokenize(self.normalize(raw_text))
        raw_text_list = [list(elem) for elem in raw_text]
        for token in self.base_vocab:
            if len(token) == 1:
                continue
            raw_text_list = self.merge(raw_text_list, winner=token)

        idx_text = []
        for elem in raw_text_list:
            for token in elem:
                idx_text.append(self.token_to_idx.get(token, self.token_to_idx['<unk>']))
        if add_eos == True:
            return [self.token_to_idx['<bos>']] + idx_text + [self.token_to_idx['<eos>']]
        else:
            return [self.token_to_idx['<bos>']] + idx_text

    def decode(self, sequence_ids):
        return "".join([self.idx_to_token[idx] for idx in sequence_ids]).replace('_', ' ')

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
