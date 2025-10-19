#include <iostream>
#include <vector>
#include <stdexcept>
#include "Perceptron.hpp"
using namespace std;

int main(void) {
    Perceptron perceptron(2);
    vector<vector<double>> X = {
        {0, 0},
        {1, 1},
        {0, 1},
        {1, 0}
    };
    vector<double> y = {0, 1, 1, 1};
    try{
        perceptron.fit(X, y);
        cout << perceptron.predicao({0, 0}) << endl;
        cout << perceptron.predicao({1, 1}) << endl;
        cout << perceptron.predicao({0, 1}) << endl;
        cout << perceptron.predicao({1, 0}) << endl;
        perceptron.mostrar_bias_pesos();
    } catch(const runtime_error& e) {
        cerr << "Erro: " << e.what() << endl;
    }
    return 0;
}