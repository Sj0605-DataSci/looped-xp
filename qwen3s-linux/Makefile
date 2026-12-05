SRC := src/main.s src/load.s src/tok.s src/model.s src/math.s src/par.s
OBJ := $(SRC:src/%.s=build/%.o)
SNAP = $(firstword $(wildcard $(HOME)/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B-Base/snapshots/*/))

qwen3: $(OBJ)
	ld -static -z noexecstack -e _start -o $@ $(OBJ)

build/%.o: src/%.s src/macros.inc
	@mkdir -p build
	as -march=armv9-a -I src $< -o $@

# symlink the Hugging Face cache files (nothing is downloaded or converted)
links:
	ln -sf $(SNAP)model.safetensors model.safetensors
	ln -sf $(SNAP)vocab.json vocab.json
	ln -sf $(SNAP)merges.txt merges.txt

clean:
	rm -rf build qwen3
.PHONY: links clean
