from flask import Flask, jsonify, request
import csv
import pandas as pd

app = Flask(__name__)

df = pd.read_csv("./data/raw/economic_indicators.csv")
print(dir(df))


# READ ALL (GET /items)
@app.route("/items", methods=["GET"])
def get_items():
    return jsonify(items), 200


# READ ONE (GET /items/<id>)
@app.route("/items/<int:item_id>", methods=["GET"])
def get_item(item_id):
    item = next((i for i in items if i["id"] == item_id), None)
    if not item:
        return jsonify({"error": "Item not found"}), 404
    return jsonify(item), 200


# CREATE (POST /items)
@app.route("/items", methods=["POST"])
def create_item():
    global next_id
    data = request.get_json()

    if not data or "name" not in data or "price" not in data:
        return jsonify({"error": "Missing 'name' or 'price'"}), 400

    new_item = {
        "id": next_id,
        "name": data["name"],
        "price": data["price"],
    }
    items.append(new_item)
    next_id += 1
    return jsonify(new_item), 201


# UPDATE (PUT /items/<id>)
@app.route("/items/<int:item_id>", methods=["PUT"])
def update_item(item_id):
    item = next((i for i in items if i["id"] == item_id), None)
    if not item:
        return jsonify({"error": "Item not found"}), 404

    data = request.get_json()
    if not data:
        return jsonify({"error": "Invalid JSON body"}), 400

    item["name"] = data.get("name", item["name"])
    item["price"] = data.get("price", item["price"])
    return jsonify(item), 200


# DELETE (DELETE /items/<id>)
@app.route("/items/<int:item_id>", methods=["DELETE"])
def delete_item(item_id):
    global items
    item = next((i for i in items if i["id"] == item_id), None)
    if not item:
        return jsonify({"error": "Item not found"}), 404

    items = [i for i in items if i["id"] != item_id]
    return jsonify({"message": f"Item {item_id} deleted"}), 200


if __name__ == "__main__":
    app.run(debug=True, port=5000)