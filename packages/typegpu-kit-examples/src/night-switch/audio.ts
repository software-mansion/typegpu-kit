export function createAudio(on: () => boolean) {
  void on;
  return {
    wake() {},
    clunk(_s: number, _n: boolean, _l: boolean) {},
    roll(_s: number, _n: number) {},
    close() {},
  };
}
