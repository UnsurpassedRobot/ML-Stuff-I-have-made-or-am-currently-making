from ModelPrototypesV5 import LogisticRegression

model = LinearRegression(1000, 0.01)

X = [[5],[10],[20],[40],[80]]
y = [1, 0.9, 0.9, 0.85, 0.7375]

model.train(X, y)

print(model.predict(X))
print(y)
