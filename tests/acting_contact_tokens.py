"""Count command inputs for the same completed Cine project and pose."""
import json
import shlex

import tiktoken


def compare():
    encoder=tiktoken.get_encoding('o200k_base')
    line='der17 alerta izq15 dudax2 frente sonrie cuerdas largo gesto'
    inputs=[['./dirige','p/rodaje/noche',line,'--cine','-m','m','-o','g/toma'],
            ['./plano','p/rodaje/noche','g/toma','-ft','-o','g/ancho'],
            ['./actua','p','g','-a','-m','m'],
            ['./matiz','p','m','--metal','16']]
    text=[shlex.join(c) for c in inputs]
    tokens=[len(encoder.encode_ordinary(c)) for c in text]
    assert tokens[2]<sum(tokens[:2])
    return dict(commands=text,tokenizer=encoder.name,version=tiktoken.__version__,
                counts=tokens,retake=[sum(tokens[:2]),tokens[2]],
                including_key=[sum(tokens[:2])+tokens[3],tokens[2]+tokens[3]])


if __name__=='__main__':
    print(json.dumps(compare()))
