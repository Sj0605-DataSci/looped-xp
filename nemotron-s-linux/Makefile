SRC := src/main.s src/load.s src/model.s src/math.s src/par.s
OBJ := $(SRC:src/%.s=build/%.o)
MODEL := ../models/Nemotron-Nano-9B-v2-Base

nemotron: $(OBJ)
	ld -static -z noexecstack -e _start -o $@ $(OBJ)

build/%.o: src/%.s src/macros.inc
	@mkdir -p build
	as -march=armv9-a -I src $< -o $@

# symlink the four shards (nothing is downloaded or converted)
links:
	for i in 1 2 3 4; do ln -sf $(MODEL)/model-0000$$i-of-00004.safetensors .; done

clean:
	rm -rf build nemotron
.PHONY: links clean
