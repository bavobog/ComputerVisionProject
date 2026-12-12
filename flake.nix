{
  description = "IMLS-SLAM dev shell (optional; CMake alone builds the project)";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-26.05";

  outputs = { nixpkgs, ... }:
    let
      systems = [ "x86_64-linux" "aarch64-linux" "x86_64-darwin" "aarch64-darwin" ];
      forAllSystems = f: nixpkgs.lib.genAttrs systems (system: f nixpkgs.legacyPackages.${system});
    in
    {
      devShells = forAllSystems (pkgs: {
        default = pkgs.mkShell {
          packages = with pkgs; [
            cmake
            ninja
            just
            eigen
            (python3.withPackages (ps: [ ps.numpy ps.matplotlib ]))
          ] ++ lib.optionals stdenv.isLinux [ heaptrack ];
        };
      });
    };
}
