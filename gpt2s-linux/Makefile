SRC := src/main.s src/load.s src/tok.s src/model.s src/math.s src/par.s src/sme.s
OBJ := $(SRC:src/%.s=build/%.o)
HF  := https://huggingface.co/openai-community/gpt2/resolve/main

gpt2: $(OBJ)
	ld -static -z noexecstack -e _start -o $@ $(OBJ)

build/%.o: src/%.s src/macros.inc
	@mkdir -p build
	as -march=armv9-a+sme2 -I src $< -o $@

# src/ is committed. To regenerate from upstream: git clone https://github.com/ArneshBanerjee/gpt2.s ../gpt2.s && make regen
UPSTREAM ?= ../gpt2.s
regen:
	python3 linuxify.py $(UPSTREAM)/src src

weights: model.safetensors vocab.json merges.txt
model.safetensors vocab.json merges.txt:
	curl -fL -o $@ $(HF)/$@

clean:
	rm -rf build gpt2
.PHONY: weights clean
