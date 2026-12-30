# Geração de Malhas: programas

Programas em Python do livro *Geração de Malhas*, de Antonio Castelo Filho, em dois volumes. São escritos para serem lidos: curtos, com os nomes do livro e sem otimizações que escondam a ideia.

English version: the codes of the English edition, *Mesh Generation*, are in the folder [english](english/README.md).

- `python/`: um arquivo para cada algoritmo.
- `figuras/`: programas que refazem as figuras e os números das tabelas. As figuras vão para `saida/`, onde ficam também as malhas que um programa calcula e outro usa.
- `testes/`: testes automáticos.
- `english/`: os mesmos códigos, da edição em inglês.

```
pip install -r requirements.txt
python -m pytest testes
cd figuras && PYTHONPATH=.:../python python figuras_delaunay.py
```

Os programas usam NumPy e, alguns, SciPy. O pacote `triangle`, do programa de Shewchuk, só serve para as comparações e tem licença própria.

## Volume 1, fundamentos e malhas no plano

| Capítulo | Arquivos |
|---|---|
| 0. Um Passeio pelos Dois Volumes | `figuras/figuras_passeio.py` |
| 1. Malhas e Transformação de Coordenadas | `transforma.py` |
| 2. Estruturas de Dados e Qualidade | `mate.py`, `mate3.py`, `forma.py` |
| 3. Malhas Algébricas e Blocos | `algebrica.py`, `blocos.py` |
| 4. Equações Diferenciais | `eliptica.py` |
| 5. Triangulações de Delaunay | `orient.py`, `no_circulo.py`, `fecho_convexo.py`, `estrutura.py`, `lawson.py`, `delaunay.py`, `restrita.py`, `relevo.py` |
| 6. Refinamento de Delaunay | `circuncentro.py`, `chew.py`, `ruppert.py` |
| 7. Avanço de Fronteira | `grade.py`, `frente.py` |
| 8. Quadtrees | `quadtree.py`, `folhas.py`, `ajuste.py` |
| 9. Otimização de Malhas | `otimo.py`, `lloyd.py` |
| 10. Malhas Dinâmicas | `molas.py`, `move.py`, `interpola.py`, `acordados.py`, `ciclo.py` |
| 11. Malhas Sobrepostas | `chimera.py` |
| 12. Adaptação | `adapta.py`, `remalha2.py` |

## Volume 2, superfícies e volumes

| Capítulo | Arquivos |
|---|---|
| 13. Malhas de Superfícies | `bspline.py`, `nurbs.py`, `rede.py`, `tutte.py`, `esferica.py` |
| 14. Modelagem Implícita | `marcha.py`, `cubos.py`, `j1a.py`, `kuhn.py`, `continua.py` |
| 15. Nuvens de Pontos | `crosta.py`, `normais.py`, `mqm.py`, `rbf.py`, `poisson.py`, `cocone.py`, `sinais.py` |
| 16. Operadores em Superfícies | `laplace.py`, `remalha.py` |
| 17. Malhas de Tetraedros | `orient3.py`, `delaunay3.py`, `refina3.py`, `frente3.py`, `fecha3.py`, `recheio.py`, `octree.py`, `melhora3.py` |
| 18. Hexaedros e Camada Limite | `hexa.py`, `camada.py` |
| 19. Malhas em Movimento no Espaço | `trocas3.py`, `ciclo3.py`, `cinto.py`, `chimera3.py` |
| 20. Aplicações | `reservatorio.py`, `aerofolio.py`, `fratura.py`, `gota.py`, `voxels.py`; `figuras/figuras_aplicacoes.py` faz as contas inteiras |

## Licença

Os códigos têm a licença MIT, no arquivo [LICENSE](LICENSE): podem ser usados, modificados e distribuídos, desde que se mantenha o aviso de autoria. A licença não se estende ao texto do livro. O pacote `triangle` tem licença própria.
